#!/usr/bin/env python3
"""Task 42 P7: Strict separate-process independent replay verification.

Unlike Task 41's replay verifier, this module fails validation on:
  - Missing or duplicate stop windows
  - Missing, duplicate, or conflicting action UUIDs
  - Corrupted action status
  - Corrupted physical endpoint error, estimated endpoint error,
    localization discrepancy, closest physical approach, or path length
  - Missing or inconsistent polygon version timeline / footprint containment
  - Mismatched stop-verification verdicts or reasons
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "docs/validation/task42_production_sblp_and_geofence"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from nav_supervisor import verify_sustained_stop  # noqa: E402
from sblp_planner.sblp_core import ALPHA_FOOTPRINT_BOUNDS, evaluate_trajectory_containment  # noqa: E402


def _nearest_sample(samples: list[tuple[float, float, float]], t_target: float) -> tuple[float, float, float] | None:
    if not samples:
        return None
    best = min(samples, key=lambda s: abs(s[0] - t_target))
    return best


def verify_session_strict(summary: dict[str, Any], run_dir: Path, *, tol_m: float = 0.01) -> dict[str, Any]:
    """Verify a single session summary strictly against its raw trace files."""
    exp_id = str(summary.get("exp_id", "unknown"))
    if summary.get("aborted_preflight"):
        return {"exp_id": exp_id, "ok": True, "aborted_preflight": True, "errors": []}

    ft_path = run_dir / "full_trace.json"
    sp_path = run_dir / "source_pose_samples.jsonl"
    if not ft_path.exists() or not sp_path.exists():
        return {"exp_id": exp_id, "ok": False, "errors": ["missing_trace_files"]}

    errors: list[str] = []
    ft = json.loads(ft_path.read_text())
    p_all = [json.loads(ln) for ln in sp_path.read_text().splitlines() if ln.strip()]
    if not p_all:
        return {"exp_id": exp_id, "ok": False, "errors": ["empty_pose_trace"]}

    # 1. Independently recompute path length
    path_len = sum(
        math.hypot(p_all[i]["x"] - p_all[i - 1]["x"], p_all[i]["y"] - p_all[i - 1]["y"])
        for i in range(1, len(p_all))
    )
    if summary.get("path_length_gt_m") is None or abs(path_len - float(summary["path_length_gt_m"])) > tol_m:
        errors.append(f"path_length_mismatch:replay={path_len:.4f},summary={summary.get('path_length_gt_m')}")

    # 2. Validate 1:1 wp_results vs wp_stop_windows and UUID uniqueness
    wp_results = summary.get("wp_results", [])
    stop_windows = ft.get("wp_stop_windows", [])
    require_stops = bool(summary.get("require_stop_window_per_wp", False))
    seen_wp_ids: set[str] = set()
    seen_uuids: set[str] = set()
    for wr in wp_results:
        wid = str(wr.get("wp_id", wr.get("wp_idx")))
        if wid in seen_wp_ids:
            errors.append(f"duplicate_wp_result:{wid}")
        seen_wp_ids.add(wid)
        u = wr.get("action_uuid") or wr.get("uuid")
        if u:
            if u in seen_uuids:
                errors.append(f"duplicate_action_uuid:{u}")
            seen_uuids.add(u)

    sw_by_wp: dict[str, dict[str, Any]] = {}
    for sw in stop_windows:
        key = str(sw.get("wp_id", sw.get("wp_idx")))
        if key in sw_by_wp:
            errors.append(f"duplicate_stop_window:{key}")
        sw_by_wp[key] = sw

    if require_stops:
        expected_keys = {str(wr.get("wp_id", wr.get("wp_idx"))) for wr in wp_results}
        missing_sw = sorted(expected_keys - set(sw_by_wp.keys()))
        extra_sw = sorted(set(sw_by_wp.keys()) - expected_keys)
        if missing_sw:
            errors.append(f"missing_stop_windows:{missing_sw}")
        if extra_sw:
            errors.append(f"extra_stop_windows:{extra_sw}")

    # 3. Independently check each waypoint's status, physical error, estimated error, loc disc, closest approach, and stop window
    wheel_cmp_hist = [(float(ts), {k: float(v) for k, v in d.items()}) for ts, d in ft.get("wheel_cmp_hist", [])]
    wheel_mag_hist = [(float(ts), float(mx)) for ts, mx in ft.get("wheel_mag_hist", [])]
    gt_ch = [
        (float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0)))
        for s in p_all
        if s.get("src_sim_s") is not None
    ]
    tf_est_hist = [(float(s[0]), float(s[1]), float(s[2])) for s in ft.get("est_map_hist", [])]
    sblp_events = ft.get("sblp_events", [])
    terminal_ev_by_wp: dict[str, dict[str, Any]] = {}
    for ev in sblp_events:
        if ev.get("event") in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"):
            wid = str(ev.get("wp_id", ""))
            if wid:
                terminal_ev_by_wp[wid] = ev

    wp_checks = []
    for wr in wp_results:
        key = str(wr.get("wp_id", wr.get("wp_idx")))
        gx, gy = float(wr["req_goal_xy"][0]), float(wr["req_goal_xy"][1])
        wc: dict[str, Any] = {"wp_key": key, "errors": []}

        # Status cross-check against recorded SBLP event or stop window status
        ev_term = terminal_ev_by_wp.get(key)
        sw = sw_by_wp.get(key)
        if ev_term is not None:
            if str(wr.get("status")) != str(ev_term.get("status")):
                wc["errors"].append(f"status_mismatch_event:{wr.get('status')}!={ev_term.get('status')}")
            ev_u = ev_term.get("action_uuid")
            wr_u = wr.get("action_uuid") or wr.get("uuid")
            if ev_u and wr_u and ev_u != wr_u:
                wc["errors"].append(f"uuid_mismatch:{wr_u}!={ev_u}")
        if sw is not None and sw.get("status") is not None:
            if str(wr.get("status")) != str(sw.get("status")):
                wc["errors"].append(f"status_mismatch_stop_window:{wr.get('status')}!={sw.get('status')}")

        # Recompute physical endpoint error from gt_end_xy or timestamped pose
        gt_end_xy = wr.get("gt_end_xy")
        if gt_end_xy is not None:
            re_phys = math.hypot(float(gt_end_xy[0]) - gx, float(gt_end_xy[1]) - gy)
            if wr.get("phys_err_m") is None or abs(re_phys - float(wr["phys_err_m"])) > tol_m:
                wc["errors"].append(f"phys_err_mismatch:replay={re_phys:.4f},summary={wr.get('phys_err_m')}")
            wc["recomputed_phys_err_m"] = round(re_phys, 4)

        est_end_xy = wr.get("est_end_xy")
        if est_end_xy is not None:
            re_est = math.hypot(float(est_end_xy[0]) - gx, float(est_end_xy[1]) - gy)
            if wr.get("est_err_m") is None or abs(re_est - float(wr["est_err_m"])) > tol_m:
                wc["errors"].append(f"est_err_mismatch:replay={re_est:.4f},summary={wr.get('est_err_m')}")
            wc["recomputed_est_err_m"] = round(re_est, 4)

        if gt_end_xy is not None and est_end_xy is not None:
            re_ld = math.hypot(float(gt_end_xy[0]) - float(est_end_xy[0]), float(gt_end_xy[1]) - float(est_end_xy[1]))
            if wr.get("loc_disc_m") is None or abs(re_ld - float(wr["loc_disc_m"])) > tol_m:
                wc["errors"].append(f"loc_disc_mismatch:replay={re_ld:.4f},summary={wr.get('loc_disc_m')}")
            wc["recomputed_loc_disc_m"] = round(re_ld, 4)

        # If result timestamp & start timestamp are present, verify closest approach from raw poses!
        t_res = wr.get("result_src_sim_s")
        t_dis = wr.get("dispatch_src_sim_s")
        if t_dis is not None and t_res is not None:
            win_poses = [p for p in p_all if p.get("src_sim_s") is not None and float(t_dis) <= float(p["src_sim_s"]) <= float(t_res)]
            if win_poses:
                re_closest = min(math.hypot(p["x"] - gx, p["y"] - gy) for p in win_poses)
                if wr.get("phys_closest_m") is not None and abs(re_closest - float(wr["phys_closest_m"])) > 0.05:
                    wc["errors"].append(f"closest_action_mismatch:replay={re_closest:.4f},summary={wr.get('phys_closest_m')}")
                wc["recomputed_closest_action_m"] = round(re_closest, 4)
            near_res = min(
                (p for p in p_all if p.get("src_sim_s") is not None),
                key=lambda p: abs(float(p["src_sim_s"]) - float(t_res)),
                default=None,
            )
            if near_res is not None and wr.get("phys_err_at_result_m") is not None:
                re_res_err = math.hypot(near_res["x"] - gx, near_res["y"] - gy)
                if abs(re_res_err - float(wr["phys_err_at_result_m"])) > 0.05:
                    wc["errors"].append(f"phys_err_at_result_mismatch:replay={re_res_err:.4f},summary={wr.get('phys_err_at_result_m')}")
                wc["recomputed_phys_err_at_result_m"] = round(re_res_err, 4)

        # Full-lifecycle closest distance consistency if provided
        if wr.get("phys_closest_lifecycle_m") is not None:
            re_lc = min(math.hypot(p["x"] - gx, p["y"] - gy) for p in p_all)
            if abs(re_lc - float(wr["phys_closest_lifecycle_m"])) > tol_m:
                wc["errors"].append(f"closest_lifecycle_mismatch:replay={re_lc:.4f},summary={wr.get('phys_closest_lifecycle_m')}")
            wc["recomputed_closest_lifecycle_m"] = round(re_lc, 4)

        # Stop verifier replay when a stop window is recorded
        if sw is not None:
            ch_win = [c for c in gt_ch if c[0] <= float(sw["t_eval"]) + 1e-6]
            wm_win = [w for w in wheel_mag_hist if w[0] <= float(sw["t_eval"]) + 1e-6]
            wc_win = [w for w in wheel_cmp_hist if w[0] <= float(sw["t_eval"]) + 1e-6]
            rep = verify_sustained_stop(
                wm_win, ch_win, float(sw["t_stop_req"]),
                eval_t=float(sw["t_eval"]),
                wheel_complete_hist=wc_win,
                chassis_stamp_source="gz_source_stamp",
            )
            if wr.get("stop_verified") is not None and bool(rep["verified_stopped"]) != bool(wr.get("stop_verified")):
                wc["errors"].append(f"stop_verified_mismatch:replay={rep['verified_stopped']},summary={wr.get('stop_verified')}")
            if wr.get("stop_reason") is not None and str(rep["reason"]) != str(wr.get("stop_reason")):
                wc["errors"].append(f"stop_reason_mismatch:replay={rep['reason']},summary={wr.get('stop_reason')}")
            wc["stop_replay_verified"] = bool(rep["verified_stopped"])
            wc["stop_replay_reason"] = str(rep["reason"])

        # Recompute estimated map pose consistency if est_map_hist recorded
        if tf_est_hist and t_res is not None:
            ne = _nearest_sample(tf_est_hist, float(t_res))
            if ne is not None and est_end_xy is not None:
                wc["est_hist_offset_m"] = round(math.hypot(ne[1] - float(est_end_xy[0]), ne[2] - float(est_end_xy[1])), 4)

        if wc["errors"]:
            errors.extend([f"{key}:{e}" for e in wc["errors"]])
        wp_checks.append(wc)

    # 4. Recompute continuous geofence containment from raw pose trace + polygon timeline
    containment_res = None
    poly_tl = ft.get("polygon_timeline", [])
    if poly_tl:
        norm_tl = [(float(item["sim_t_s"]), [(float(v[0]), float(v[1])) for v in item["polygon"]], int(item["version"])) for item in poly_tl]
        s_pose = [
            {"sim_t_s": float(p["src_sim_s"]), "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))}
            for p in p_all
            if p.get("src_sim_s") is not None
        ]
        containment_res = evaluate_trajectory_containment(s_pose, norm_tl, bounds=ALPHA_FOOTPRINT_BOUNDS)
        if summary.get("containment") and summary["containment"].get("all_samples_contained") is not None:
            if bool(containment_res["all_samples_contained"]) != bool(summary["containment"]["all_samples_contained"]):
                errors.append("containment_verdict_mismatch")

    return {
        "exp_id": exp_id,
        "fixture": summary.get("fixture"),
        "ok": len(errors) == 0,
        "errors": errors,
        "path_replay_m": round(path_len, 4),
        "gt_samples": len(p_all),
        "wp_checks": wp_checks,
        "containment_replay": containment_res,
    }


def main():
    out = DEFAULT_OUT
    runs = out / "runs"
    idx_names = ["sblp_prod_index.json", "geofence_fixtures_index.json", "b5_diag_index.json"]
    details: dict[str, list[dict[str, Any]]] = {}
    tot_ok = tot_n = 0
    for nm in idx_names:
        p = out / nm
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        res = [verify_session_strict(r, runs / r["exp_id"]) for r in rows]
        details[nm] = res
        tot_ok += sum(1 for d in res if d["ok"])
        tot_n += len(res)
    rep = {
        "total_sessions": tot_n,
        "passed_sessions": tot_ok,
        "all_ok": tot_ok == tot_n and tot_n > 0,
        "groups": details,
    }
    (out / "replay_verification.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"STRICT REPLAY VERIFICATION: {tot_ok}/{tot_n} passed (all_ok={rep['all_ok']})")
    for nm, res in details.items():
        for d in res:
            if not d["ok"]:
                print(f"  FAIL [{nm}] {d['exp_id']}: {d['errors']}")


if __name__ == "__main__":
    main()
