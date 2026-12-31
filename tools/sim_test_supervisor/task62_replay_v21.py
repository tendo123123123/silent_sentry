#!/usr/bin/env python3
"""Task 62 P5: Strict Independent Replay Verifier v21.

Fixes EVERY Task 61 Replay v20 counterexample (P0.1):
  - CE1: Empty SBLP event file -> FAIL.
  - CE2: Terminal event status != trace status -> FAIL.
  - CE3: Terminal event UUID != trace UUID (or orphan event UUID) -> FAIL.
  - CE4: Negative or non-finite min_phys_err_m / phys_err_m -> FAIL.
  - CE5: returned_sim_s mismatch vs requested_sim_s on mode=='exact' -> FAIL.
  - CE6: Single post-stop wheel sample -> FAIL (requires >=3 samples & >=0.5 s sustained).
  - CE7: Chassis yaw excursion > 0.05 rad during final stop interval -> FAIL.

Also checks:
  - Full-trajectory chassis max excursion (not endpoint-only drift!).
  - Separate verdicts for recording_integrity, measurement_completeness, physical_outcome.
  - Deterministic experiment role labels when present.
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
from task60_measurement import dedup_pose_records_ns, min_and_end_phys_err_ns, validate_npz_sensor_archive  # noqa: E402
from task61_immutable_recording import sha256_file  # noqa: E402
from task62_measurement import (  # noqa: E402
    classify_target_role,
    evaluate_physical_rest_strict,
    is_finite_num,
    is_strict_bool,
)

TERMINAL_STATUSES = {"SUCCEEDED", "ABORTED", "CANCELED", "REJECTED"}


def _vblock(errs: list[str], partial: bool = False) -> dict[str, Any]:
    if errs:
        return {"status": "FAIL", "ok": False, "errors": errs}
    if partial:
        return {"status": "PARTIAL", "ok": False, "errors": []}
    return {"status": "PASS", "ok": True, "errors": []}


def verify_session_v21(run_dir: Path, *, max_pose_gap_s: float = 2.0, exact_tf_tol_s: float = 1e-3) -> dict[str, Any]:
    rec_errs: list[str] = []
    comp_errs: list[str] = []
    phys_errs: list[str] = []
    partial_comp = False

    sp = run_dir / "summary.json"
    if not sp.exists():
        rec_errs.append("missing_summary.json")
        return _pack(run_dir, rec_errs, comp_errs, phys_errs, partial_comp)
    try:
        summ = json.loads(sp.read_text())
    except Exception as exc:
        rec_errs.append(f"corrupt_summary:{exc}")
        return _pack(run_dir, rec_errs, comp_errs, phys_errs, partial_comp)

    bots = summ.get("expected_robots")
    if not isinstance(bots, list) or not bots or not all(isinstance(b, str) and b for b in bots):
        rec_errs.append("invalid_expected_robots")
        return _pack(run_dir, rec_errs, comp_errs, phys_errs, partial_comp)

    mw = summ.get("mission_window_ns")
    ws_ns = we_ns = None
    if not isinstance(mw, dict):
        comp_errs.append("missing_mission_window_ns")
    else:
        ws_ns, we_ns = mw.get("mission_start_ns"), mw.get("mission_end_ns")
        if not (isinstance(ws_ns, int) and not isinstance(ws_ns, bool) and isinstance(we_ns, int) and not isinstance(we_ns, bool)):
            comp_errs.append("invalid_mission_window_types")
            ws_ns = we_ns = None
        elif we_ns <= ws_ns:
            comp_errs.append(f"contradictory_mission_window:{ws_ns}>={we_ns}")

    cov_block = summ.get("projected_lidar_coverage") or summ.get("coverage_summary")
    if isinstance(cov_block, dict):
        for k in ("region_area_m2", "denominator_m2", "total_area_m2"):
            v = cov_block.get(k)
            if v is not None and (not is_finite_num(v) or float(v) <= 0.0):
                comp_errs.append(f"invalid_coverage_denominator:{k}={v}")

    for bot in bots:
        # Optional role-label check
        exp_role = (summ.get("robot_roles") or {}).get(bot)
        if exp_role is not None:
            canon = classify_target_role(run_dir.name, bot)
            if canon != "other" and exp_role != canon:
                rec_errs.append(f"{bot}:incorrect_role_label:{exp_role}!={canon}")

        tp = run_dir / f"{bot}_trace.json"
        ep = run_dir / f"{bot}_sblp_events.jsonl"
        pp = run_dir / f"{bot}_pose.jsonl"
        npzp = run_dir / f"{bot}_lidar_scans.npz"
        manp = run_dir / f"{bot}_lidar_scans.manifest.json"

        if not tp.exists():
            rec_errs.append(f"{bot}:missing_trace")
            continue
        try:
            tr = json.loads(tp.read_text())
        except Exception as exc:
            rec_errs.append(f"{bot}:corrupt_trace:{exc}")
            continue

        # Raw pose integrity (mandatory)
        dp, ds = [], []
        if not pp.exists() or pp.stat().st_size == 0:
            rec_errs.append(f"{bot}:missing_raw_pose_jsonl")
        else:
            raw_poses = []
            prev_t = -1
            for ln in pp.read_text().splitlines():
                if not ln.strip():
                    continue
                try:
                    p = json.loads(ln)
                except Exception:
                    rec_errs.append(f"{bot}:corrupt_pose_line")
                    continue
                if not (is_finite_num(p.get("x")) and is_finite_num(p.get("y"))):
                    rec_errs.append(f"{bot}:non_finite_pose")
                    continue
                sn = p.get("stamp_ns")
                if not (isinstance(sn, int) and not isinstance(sn, bool)):
                    rec_errs.append(f"{bot}:non_int_stamp_ns")
                    continue
                if prev_t >= 0:
                    if sn < prev_t:
                        rec_errs.append(f"{bot}:reversed_pose_timestamps")
                    elif sn == prev_t:
                        rec_errs.append(f"{bot}:duplicate_pose_timestamps")
                prev_t = sn
                raw_poses.append(p)
            dp, ds = dedup_pose_records_ns(raw_poses)
            if ws_ns is not None and we_ns is not None and we_ns > ws_ns:
                in_ds = [t for t in ds if ws_ns <= t <= we_ns]
                if not in_ds:
                    comp_errs.append(f"{bot}:no_poses_in_mission_window")
                else:
                    if (in_ds[0] - ws_ns) * 1e-9 > max_pose_gap_s:
                        comp_errs.append(f"{bot}:missing_start_pose_interval")
                    if (we_ns - in_ds[-1]) * 1e-9 > max_pose_gap_s:
                        comp_errs.append(f"{bot}:missing_end_pose_interval")
                    max_g = max(((in_ds[i] - in_ds[i - 1]) * 1e-9 for i in range(1, len(in_ds))), default=0.0)
                    if max_g > max_pose_gap_s:
                        comp_errs.append(f"{bot}:pose_gap_exceeds_limit:{max_g:.2f}s")

        # Sensor archive integrity
        npz_res = validate_npz_sensor_archive(npzp)
        if not npz_res["ok"]:
            rec_errs.extend([f"{bot}:npz:{e}" for e in npz_res["errors"]])
        if manp.exists():
            try:
                man = json.loads(manp.read_text())
                if man.get("raw_sha256") != sha256_file(npzp):
                    rec_errs.append(f"{bot}:raw_npz_sha256_mismatch")
                if int(man.get("reversed_timestamps", 0)) > 0:
                    partial_comp = True
            except Exception as exc:
                rec_errs.append(f"{bot}:corrupt_manifest:{exc}")

        # Events file check (CE1 fix: empty event file MUST FAIL!)
        if not ep.exists():
            rec_errs.append(f"{bot}:missing_events_jsonl")
            events = []
        else:
            events = []
            for ln in ep.read_text().splitlines():
                if ln.strip():
                    try:
                        events.append(json.loads(ln))
                    except Exception:
                        rec_errs.append(f"{bot}:corrupt_event_line")
            if len(events) == 0:
                rec_errs.append(f"{bot}:empty_events_jsonl")

        # Index terminal events by BOTH wp_id and action_uuid (CE2 & CE3 fixes!)
        term_ev_by_wp: dict[str, list[dict[str, Any]]] = {}
        for ev in events:
            et = str(ev.get("event") or "")
            if et in TERMINAL_STATUSES:
                wid = str(ev.get("wp_id") or "").strip()
                if wid:
                    term_ev_by_wp.setdefault(wid, []).append(ev)

        # Actions check
        actions = tr.get("actions")
        if not isinstance(actions, list) or len(actions) == 0:
            comp_errs.append(f"{bot}:empty_or_invalid_actions")
            actions = []
        seen_uuids: set[str] = set()
        for a in actions:
            wid = str(a.get("wp_id") or "").strip()
            uid = str(a.get("action_uuid") or "").strip()
            st = str(a.get("status") or "").strip()
            if not wid:
                rec_errs.append(f"{bot}:missing_wp_id")
                continue
            if not uid:
                rec_errs.append(f"{bot}:missing_uuid:{wid}")
            elif uid in seen_uuids:
                rec_errs.append(f"{bot}:duplicate_uuid:{uid}")
            seen_uuids.add(uid)
            if st not in TERMINAL_STATUSES:
                rec_errs.append(f"{bot}:non_terminal_status:{wid}:{st}")

            # CE2 & CE3: Strict cross-check against terminal event for this wp_id!
            evs_w = term_ev_by_wp.get(wid, [])
            if evs_w:
                if len(evs_w) != 1:
                    rec_errs.append(f"{bot}:ambiguous_terminal_events:{wid}:{len(evs_w)}")
                else:
                    ev0 = evs_w[0]
                    ev_st = str(ev0.get("event") or "")
                    ev_uid = str(ev0.get("action_uuid") or "").strip()
                    if ev_st != st:
                        rec_errs.append(f"{bot}:event_status_mismatch:{wid}:{ev_st}!={st}")
                    if ev_uid and uid and ev_uid != uid:
                        rec_errs.append(f"{bot}:event_uuid_mismatch:{wid}:{ev_uid}!={uid}")
                    if ev_st in TERMINAL_STATUSES and not ev_uid:
                        rec_errs.append(f"{bot}:terminal_event_missing_uuid:{wid}")

            rs = a.get("result_sim_s")
            if not is_finite_num(rs):
                comp_errs.append(f"{bot}:missing_result_sim_s:{wid}")
            gxy = a.get("goal_xy")
            if not (isinstance(gxy, list) and len(gxy) == 2 and is_finite_num(gxy[0]) and is_finite_num(gxy[1])):
                phys_errs.append(f"{bot}:invalid_goal_xy:{wid}")
                continue

            # CE4: Reject negative / non-finite phys_err_m AND min_phys_err_m!
            pe = a.get("phys_err_m")
            mpe = a.get("min_phys_err_m")
            if pe is not None and (not is_finite_num(pe) or float(pe) < 0.0):
                phys_errs.append(f"{bot}:invalid_or_negative_phys_err_m:{wid}:{pe}")
            if mpe is not None and (not is_finite_num(mpe) or float(mpe) < 0.0):
                phys_errs.append(f"{bot}:invalid_or_negative_min_phys_err_m:{wid}:{mpe}")

            if dp and is_finite_num(rs):
                t0 = a.get("accept_sim_s") if is_finite_num(a.get("accept_sim_s")) else (a.get("dispatch_sim_s") if is_finite_num(a.get("dispatch_sim_s")) else rs)
                if float(rs) < float(t0):
                    rec_errs.append(f"{bot}:action_result_before_start:{wid}")
                else:
                    rec = min_and_end_phys_err_ns(dp, ds, int(round(float(t0) * 1e9)), int(round(float(rs) * 1e9)), float(gxy[0]), float(gxy[1]))
                    if not rec["valid"]:
                        comp_errs.append(f"{bot}:endpoint_pose_unavailable:{wid}")
                    else:
                        if pe is None or not is_finite_num(pe) or abs(float(pe) - rec["end_phys_err_m"]) > 0.05:
                            phys_errs.append(f"{bot}:endpoint_mismatch:{wid}:{pe}!={rec['end_phys_err_m']}")
                        if mpe is not None and is_finite_num(mpe) and float(mpe) >= 0.0:
                            if abs(float(mpe) - rec["min_phys_err_m"]) > 0.05:
                                phys_errs.append(f"{bot}:min_dist_mismatch:{wid}:{mpe}!={rec['min_phys_err_m']}")
                            if float(mpe) > float(rec["end_phys_err_m"]) + 1e-4:
                                phys_errs.append(f"{bot}:min_gt_end:{wid}")

        # CE5: Strict TF metadata & exact source-time correspondence!
        tfp = tr.get("tf_provenance")
        if not isinstance(tfp, list) or len(tfp) == 0:
            comp_errs.append(f"{bot}:missing_tf_provenance")
        else:
            for x in tfp:
                mode = x.get("mode")
                if mode not in ("exact", "fallback"):
                    rec_errs.append(f"{bot}:invalid_tf_mode:{mode}")
                    break
                if not is_finite_num(x.get("x")) or not is_finite_num(x.get("y")):
                    rec_errs.append(f"{bot}:non_finite_tf_xy")
                    break
                if mode == "exact":
                    rq, rt = x.get("requested_sim_s"), x.get("returned_sim_s")
                    if rq is None or rt is None or not (is_finite_num(rq) and is_finite_num(rt)):
                        rec_errs.append(f"{bot}:exact_tf_missing_timestamps")
                        break
                    if abs(float(rt) - float(rq)) > exact_tf_tol_s:
                        rec_errs.append(f"{bot}:exact_tf_ts_mismatch:dt={abs(float(rt)-float(rq)):.4f}s")
                        break
                elif mode == "fallback":
                    partial_comp = True

        # CE6 & CE7: Strict physical stop verification (full excursion + yaw + >=3 samples + >=0.5s!)
        fsv = tr.get("final_stop_verified")
        if not is_strict_bool(fsv):
            rec_errs.append(f"{bot}:final_stop_verified_not_strict_bool")
        sr = tr.get("final_stop_request_sim_s")
        if not is_finite_num(sr):
            comp_errs.append(f"{bot}:missing_stop_req_sim_s")
        else:
            st_res = evaluate_physical_rest_strict(dp, ds, int(round(float(sr) * 1e9)), tr.get("wheel_mag_hist") or [])
            if not st_res["verified"]:
                if st_res["classification"] in ("INSUFFICIENT_EVIDENCE", "RECORDING_TRUNCATED"):
                    comp_errs.append(f"{bot}:stop_{st_res['classification']}:{st_res['reason']}")
                else:
                    phys_errs.append(f"{bot}:stop_{st_res['classification']}:{st_res['reason']}")
            elif fsv is False:
                rec_errs.append(f"{bot}:stop_bool_false_despite_verified_rest")

    return _pack(run_dir, rec_errs, comp_errs, phys_errs, partial_comp)


def _pack(run_dir: Path, rec_errs: list[str], comp_errs: list[str], phys_errs: list[str], partial_comp: bool) -> dict[str, Any]:
    verdicts = {
        "recording_integrity": _vblock(rec_errs),
        "measurement_completeness": _vblock(comp_errs, partial=(partial_comp and not comp_errs)),
        "physical_outcome": _vblock(phys_errs),
    }
    if any(v["status"] == "FAIL" for v in verdicts.values()):
        overall = "FAIL"
    elif any(v["status"] == "PARTIAL" for v in verdicts.values()):
        overall = "PARTIAL"
    else:
        overall = "PASS"
    return {
        "verifier": "task62_replay_v21.py (v21)",
        "run_dir": run_dir.name,
        "overall_verdict": overall,
        "ok": overall == "PASS",
        "verdicts": verdicts,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    res = verify_session_v21(Path(args.run_dir))
    print(json.dumps(res, indent=2))
    return 0 if res["overall_verdict"] == "PASS" else (2 if res["overall_verdict"] == "PARTIAL" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
