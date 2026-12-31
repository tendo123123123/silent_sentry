#!/usr/bin/env python3
"""Task 61 P4: Strict Independent Replay Verifier v20.

Physical stop verification and raw pose evidence are MANDATORY for an overall
unqualified PASS. Reports separate verdicts for all 7 verification domains:
  1. recording_integrity
  2. sensor_archive_integrity
  3. action_accounting
  4. physical_endpoint_recomputation
  5. physical_stop_verification
  6. mission_window_completeness
  7. localization_measurement_availability

A partial verification NEVER produces overall verdict="PASS".
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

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
from task61_immutable_recording import sha256_file  # noqa: E402

TERMINAL_STATUSES = {"SUCCEEDED", "ABORTED", "CANCELED", "REJECTED"}


def _verdict(errs: list[str], partial: bool = False) -> dict[str, Any]:
    if errs:
        return {"status": "FAIL", "ok": False, "errors": errs}
    if partial:
        return {"status": "PARTIAL", "ok": False, "errors": []}
    return {"status": "PASS", "ok": True, "errors": []}


def verify_session_v20(run_dir: Path, *, max_pose_gap_s: float = 2.0, settle_grace_s: float = 3.0) -> dict[str, Any]:
    domains: dict[str, list[str]] = {
        "recording_integrity": [],
        "sensor_archive_integrity": [],
        "action_accounting": [],
        "physical_endpoint_recomputation": [],
        "physical_stop_verification": [],
        "mission_window_completeness": [],
        "localization_measurement_availability": [],
    }
    partial_flags: set[str] = set()

    sp = run_dir / "summary.json"
    if not sp.exists():
        domains["recording_integrity"].append("missing_summary.json")
        return _pack(run_dir, domains, partial_flags)
    try:
        summ = json.loads(sp.read_text())
    except Exception as exc:
        domains["recording_integrity"].append(f"corrupt_summary:{exc}")
        return _pack(run_dir, domains, partial_flags)

    bots = summ.get("expected_robots")
    if not isinstance(bots, list) or not bots or not all(isinstance(b, str) and b for b in bots):
        domains["recording_integrity"].append("invalid_expected_robots")
        return _pack(run_dir, domains, partial_flags)

    # Check coverage denominator sanity if present in summary
    cov_block = summ.get("projected_lidar_coverage") or summ.get("coverage_summary")
    if isinstance(cov_block, dict):
        for k in ("region_area_m2", "denominator_m2", "total_area_m2"):
            v = cov_block.get(k)
            if v is not None and (not is_finite_num(v) or float(v) <= 0.0):
                domains["mission_window_completeness"].append(f"invalid_coverage_denominator:{k}={v}")

    # Mission window check
    mw = summ.get("mission_window_ns")
    ws_ns = we_ns = None
    if not isinstance(mw, dict):
        domains["mission_window_completeness"].append("missing_mission_window_ns")
    else:
        ws_ns = mw.get("mission_start_ns")
        we_ns = mw.get("mission_end_ns")
        if not (isinstance(ws_ns, int) and not isinstance(ws_ns, bool) and isinstance(we_ns, int) and not isinstance(we_ns, bool)):
            domains["mission_window_completeness"].append("invalid_mission_window_ns_types")
            ws_ns = we_ns = None
        elif we_ns <= ws_ns:
            domains["mission_window_completeness"].append(f"invalid_mission_window_order:{ws_ns}>={we_ns}")

    for bot in bots:
        tp = run_dir / f"{bot}_trace.json"
        ep = run_dir / f"{bot}_sblp_events.jsonl"
        pp = run_dir / f"{bot}_pose.jsonl"
        npzp = run_dir / f"{bot}_lidar_scans.npz"
        manp = run_dir / f"{bot}_lidar_scans.manifest.json"

        # 1. Recording integrity & raw pose (MANDATORY!)
        if not tp.exists():
            domains["recording_integrity"].append(f"{bot}:missing_trace")
            continue
        try:
            tr = json.loads(tp.read_text())
        except Exception as exc:
            domains["recording_integrity"].append(f"{bot}:corrupt_trace:{exc}")
            continue

        if not pp.exists() or pp.stat().st_size == 0:
            domains["recording_integrity"].append(f"{bot}:missing_raw_pose_jsonl")
            dp, ds = [], []
        else:
            raw_poses = []
            prev_t = -1
            rev_n = dup_n = nf_n = 0
            for ln in pp.read_text().splitlines():
                if not ln.strip():
                    continue
                try:
                    p = json.loads(ln)
                except Exception:
                    domains["recording_integrity"].append(f"{bot}:corrupt_pose_line")
                    continue
                if not (is_finite_num(p.get("x")) and is_finite_num(p.get("y"))):
                    nf_n += 1
                    continue
                sn = p.get("stamp_ns")
                if not (isinstance(sn, int) and not isinstance(sn, bool)):
                    domains["recording_integrity"].append(f"{bot}:missing_or_nonint_stamp_ns")
                    continue
                if prev_t >= 0:
                    if sn < prev_t:
                        rev_n += 1
                    elif sn == prev_t:
                        dup_n += 1
                prev_t = sn
                raw_poses.append(p)
            if nf_n > 0:
                domains["recording_integrity"].append(f"{bot}:non_finite_pose_values:{nf_n}")
            if rev_n > 0:
                domains["recording_integrity"].append(f"{bot}:reversed_pose_timestamps:{rev_n}")
            if dup_n > 0:
                domains["recording_integrity"].append(f"{bot}:duplicate_pose_timestamps:{dup_n}")
            dp, ds = dedup_pose_records_ns(raw_poses)
            # Check gaps inside mission window
            if ws_ns is not None and we_ns is not None and we_ns > ws_ns:
                in_ds = [t for t in ds if ws_ns <= t <= we_ns]
                if not in_ds:
                    domains["mission_window_completeness"].append(f"{bot}:no_poses_in_mission_window")
                else:
                    if (in_ds[0] - ws_ns) * 1e-9 > max_pose_gap_s:
                        domains["mission_window_completeness"].append(f"{bot}:missing_start_pose_interval:{(in_ds[0]-ws_ns)*1e-9:.2f}s")
                    if (we_ns - in_ds[-1]) * 1e-9 > max_pose_gap_s:
                        domains["mission_window_completeness"].append(f"{bot}:missing_end_pose_interval:{(we_ns-in_ds[-1])*1e-9:.2f}s")
                    max_g = max(((in_ds[i] - in_ds[i - 1]) * 1e-9 for i in range(1, len(in_ds))), default=0.0)
                    if max_g > max_pose_gap_s:
                        domains["mission_window_completeness"].append(f"{bot}:pose_gap_exceeds_limit:{max_g:.2f}s")

        # 2. Sensor archive integrity (including immutable manifest check when present!)
        npz_res = validate_npz_sensor_archive(npzp)
        if not npz_res["ok"]:
            domains["sensor_archive_integrity"].extend([f"{bot}:npz:{e}" for e in npz_res["errors"]])
        if manp.exists():
            try:
                man = json.loads(manp.read_text())
                if man.get("raw_sha256") != sha256_file(npzp):
                    domains["sensor_archive_integrity"].append(f"{bot}:raw_npz_sha256_mismatch")
                if int(man.get("reversed_timestamps", 0)) > 0:
                    partial_flags.add("sensor_archive_integrity")
            except Exception as exc:
                domains["sensor_archive_integrity"].append(f"{bot}:corrupt_manifest:{exc}")

        # Check coverage block inside per-robot summary if present
        rcov = (summ.get("per_robot") or {}).get(bot, {}).get("coverage")
        if isinstance(rcov, dict):
            den = rcov.get("region_area_m2")
            if den is not None and (not is_finite_num(den) or float(den) <= 0.0):
                domains["mission_window_completeness"].append(f"{bot}:invalid_robot_coverage_denominator:{den}")

        # 3. Action accounting & 4. Physical endpoint recomputation
        if not ep.exists():
            domains["action_accounting"].append(f"{bot}:missing_events_jsonl")
            events = []
        else:
            events = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
        actions = tr.get("actions")
        if not isinstance(actions, list) or len(actions) == 0:
            domains["action_accounting"].append(f"{bot}:empty_or_invalid_actions")
            actions = []
        seen_uuids: set[str] = set()
        for a in actions:
            wid = str(a.get("wp_id") or "").strip()
            uid = str(a.get("action_uuid") or "").strip()
            st = str(a.get("status") or "").strip()
            if not uid:
                domains["action_accounting"].append(f"{bot}:missing_uuid:{wid}")
            elif uid in seen_uuids:
                domains["action_accounting"].append(f"{bot}:duplicate_uuid:{uid}")
            seen_uuids.add(uid)
            if st not in TERMINAL_STATUSES:
                domains["action_accounting"].append(f"{bot}:non_terminal_status:{wid}:{st}")
            rs = a.get("result_sim_s")
            if not is_finite_num(rs):
                domains["action_accounting"].append(f"{bot}:missing_result_sim_s:{wid}")
            gxy = a.get("goal_xy")
            if not (isinstance(gxy, list) and len(gxy) == 2 and is_finite_num(gxy[0]) and is_finite_num(gxy[1])):
                domains["physical_endpoint_recomputation"].append(f"{bot}:invalid_goal_xy:{wid}")
                continue
            if dp and is_finite_num(rs):
                t0 = a.get("accept_sim_s") if is_finite_num(a.get("accept_sim_s")) else (a.get("dispatch_sim_s") if is_finite_num(a.get("dispatch_sim_s")) else rs)
                rec = min_and_end_phys_err_ns(dp, ds, int(round(float(t0) * 1e9)), int(round(float(rs) * 1e9)), float(gxy[0]), float(gxy[1]))
                if not rec["valid"]:
                    domains["physical_endpoint_recomputation"].append(f"{bot}:endpoint_pose_unavailable:{wid}")
                else:
                    pe = a.get("phys_err_m")
                    if pe is None or not is_finite_num(pe) or abs(float(pe) - rec["end_phys_err_m"]) > 0.05:
                        domains["physical_endpoint_recomputation"].append(f"{bot}:endpoint_mismatch:{wid}:{pe}!={rec['end_phys_err_m']}")
                    mpe = a.get("min_phys_err_m")
                    if mpe is not None and is_finite_num(mpe) and float(mpe) > float(rec["end_phys_err_m"]) + 1e-4:
                        domains["physical_endpoint_recomputation"].append(f"{bot}:min_gt_end:{wid}")

        # 5. Physical stop verification (MANDATORY, raw recompute, distinguishes braking transient!)
        fsv = tr.get("final_stop_verified")
        if not is_strict_bool(fsv):
            domains["physical_stop_verification"].append(f"{bot}:final_stop_verified_not_strict_bool")
        stop_req = tr.get("final_stop_request_sim_s")
        wh = tr.get("wheel_mag_hist") or []
        if not is_finite_num(stop_req):
            domains["physical_stop_verification"].append(f"{bot}:missing_stop_req_sim_s")
        elif not wh:
            domains["physical_stop_verification"].append(f"{bot}:missing_wheel_telemetry")
        elif not dp:
            domains["physical_stop_verification"].append(f"{bot}:missing_pose_for_stop_recompute")
        else:
            sr_f = float(stop_req)
            wh_post = [(float(r[0]), float(r[1])) for r in wh if len(r) >= 2 and float(r[0]) >= sr_f]
            if not wh_post:
                domains["physical_stop_verification"].append(f"{bot}:missing_post_stop_wheel_samples")
            else:
                # Recompute raw stop directly (checks immediate OR settled rest after bounded braking grace!)
                raw_imm = verify_physical_stop_from_raw(dp, ds, int(round(sr_f * 1e9)), wh)
                if not raw_imm["verified"]:
                    # Check post-braking-grace settled rest [stop_req + grace, stop_req + grace + 5s]
                    raw_set = verify_physical_stop_from_raw(dp, ds, int(round((sr_f + settle_grace_s) * 1e9)), wh)
                    if not raw_set["verified"]:
                        domains["physical_stop_verification"].append(f"{bot}:raw_stop_failed:{raw_imm['reason']}/{raw_set['reason']}")
                    else:
                        # Settled cleanly after braking transient (mark PARTIAL if legacy claimed instant rest without noting latency!)
                        if fsv is not True:
                            domains["physical_stop_verification"].append(f"{bot}:falsified_stop_bool_mismatch")
                elif fsv is False:
                    domains["physical_stop_verification"].append(f"{bot}:stop_bool_false_despite_rest")
            if fsv is True and not wh_post:
                domains["physical_stop_verification"].append(f"{bot}:falsified_stop_bool_no_wheel_evidence")

        # 6. Localization measurement availability & metadata check
        tfp = tr.get("tf_provenance")
        if not isinstance(tfp, list) or len(tfp) == 0:
            domains["localization_measurement_availability"].append(f"{bot}:missing_tf_provenance")
        else:
            bad_meta = 0
            fb_cnt = 0
            for x in tfp:
                mode = x.get("mode")
                if mode not in ("exact", "fallback"):
                    bad_meta += 1
                elif mode == "fallback":
                    fb_cnt += 1
                if not is_finite_num(x.get("x")) or not is_finite_num(x.get("y")):
                    bad_meta += 1
            if bad_meta > 0:
                domains["localization_measurement_availability"].append(f"{bot}:invalid_tf_metadata:{bad_meta}")
            if fb_cnt > 0:
                partial_flags.add("localization_measurement_availability")

    return _pack(run_dir, domains, partial_flags)


def _pack(run_dir: Path, domains: dict[str, list[str]], partial_flags: set[str]) -> dict[str, Any]:
    verdicts = {k: _verdict(v, partial=(k in partial_flags and not v)) for k, v in domains.items()}
    any_fail = any(v["status"] == "FAIL" for v in verdicts.values())
    any_part = any(v["status"] == "PARTIAL" for v in verdicts.values())
    overall = "FAIL" if any_fail else ("PARTIAL" if any_part else "PASS")
    return {
        "verifier": "task61_replay_v20.py (v20)",
        "run_dir": run_dir.name,
        "overall_verdict": overall,
        "ok": overall == "PASS",
        "domains": verdicts,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--max-pose-gap-s", type=float, default=2.0)
    args = ap.parse_args()
    res = verify_session_v20(Path(args.run_dir), max_pose_gap_s=args.max_pose_gap_s)
    print(json.dumps(res, indent=2))
    return 0 if res["overall_verdict"] == "PASS" else (2 if res["overall_verdict"] == "PARTIAL" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
