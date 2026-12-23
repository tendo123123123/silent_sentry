#!/usr/bin/env python3
"""Task 41 P8: Separate-process independent replay verification of full non-truncated traces."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task41_coordinate_and_continuous_navigation"
RUNS = OUT / "runs"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from nav_supervisor import verify_sustained_stop  # noqa: E402


def _verify_session(summary: dict[str, Any]) -> dict[str, Any]:
    exp_id = summary["exp_id"]
    run_dir = RUNS / exp_id
    ft_path = run_dir / "full_trace.json"
    sp_path = run_dir / "source_pose_samples.jsonl"

    if summary.get("aborted_preflight"):
        return {"exp_id": exp_id, "ok": True, "aborted_preflight": True}
    if not ft_path.exists() or not sp_path.exists():
        return {"exp_id": exp_id, "ok": False, "error": "missing_trace_files"}

    ft = json.loads(ft_path.read_text())
    p_all = [json.loads(ln) for ln in sp_path.read_text().splitlines() if ln.strip()]

    path_len = sum(
        math.hypot(p_all[i]["x"] - p_all[i - 1]["x"], p_all[i]["y"] - p_all[i - 1]["y"])
        for i in range(1, len(p_all))
    )
    path_diff = abs(path_len - float(summary["path_length_gt_m"]))
    path_ok = path_diff <= 0.002

    # Replay 4-wheel sustained stop verifier if windows + complete wheel hist exist
    wheel_cmp_hist = [(float(ts), {k: float(v) for k, v in d.items()}) for ts, d in ft.get("wheel_cmp_hist", [])]
    wheel_mag_hist = [(float(ts), float(mx)) for ts, mx in ft.get("wheel_mag_hist", [])]
    gt_ch = [
        (float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0)))
        for s in p_all
        if s.get("src_sim_s") is not None
    ]
    stop_windows = ft.get("wp_stop_windows", [])
    wp_results = summary.get("wp_results", [])
    stop_checks = []
    stops_ok = True
    for sw in stop_windows:
        wi = sw["wp_idx"]
        wr = next((w for w in wp_results if w.get("wp_idx") == wi), None)
        if wr is None:
            stops_ok = False
            stop_checks.append({"wp_idx": wi, "ok": False, "error": "missing_wp_result"})
            continue
        ch_win = [c for c in gt_ch if c[0] <= float(sw["t_eval"]) + 1e-6]
        wm_win = [w for w in wheel_mag_hist if w[0] <= float(sw["t_eval"]) + 1e-6]
        wc_win = [w for w in wheel_cmp_hist if w[0] <= float(sw["t_eval"]) + 1e-6]
        rep = verify_sustained_stop(
            wm_win, ch_win, float(sw["t_stop_req"]),
            eval_t=float(sw["t_eval"]),
            wheel_complete_hist=wc_win,
            chassis_stamp_source="gz_source_stamp",
        )
        match = (bool(rep["verified_stopped"]) == bool(wr.get("stop_verified"))) and (rep["reason"] == wr.get("stop_reason"))
        if not match:
            stops_ok = False
        stop_checks.append({
            "wp_idx": wi,
            "match": match,
            "live_verified": wr.get("stop_verified"),
            "replay_verified": bool(rep["verified_stopped"]),
            "live_reason": wr.get("stop_reason"),
            "replay_reason": rep["reason"],
        })

    # Verify non-origin initial map prior reflected in /obstacle/diagnostics tf_tx/ty
    prior = summary.get("initial_map_prior", [0.0, 0.0, 0.0, 0.0])
    d_hist = ft.get("diag_hist", [])
    first_diag_err = None
    if d_hist and d_hist[0].get("tf_tx") is not None and d_hist[0].get("tf_ty") is not None:
        first_diag_err = round(math.hypot(float(d_hist[0]["tf_tx"]) - prior[0], float(d_hist[0]["tf_ty"]) - prior[1]), 4)

    return {
        "exp_id": exp_id,
        "fixture": summary.get("fixture"),
        "ok": path_ok and stops_ok,
        "path_live_m": summary["path_length_gt_m"],
        "path_replay_m": round(path_len, 4),
        "path_diff_m": round(path_diff, 5),
        "path_ok": path_ok,
        "stops_ok": stops_ok,
        "stop_checks": stop_checks,
        "gt_samples": len(p_all),
        "odom_samples": len(ft.get("odom_hist", [])),
        "cmd_samples": len(ft.get("cmd_hist", [])),
        "wheel_cmp_samples": len(wheel_cmp_hist),
        "diag_samples": len(d_hist),
        "first_diag_prior_offset_m": first_diag_err,
    }


def main():
    single_p = OUT / "single_nav_index.json"
    sblp_p = OUT / "sblp_sessions_index.json"
    single = json.loads(single_p.read_text()) if single_p.exists() else []
    sblp = json.loads(sblp_p.read_text()) if sblp_p.exists() else []

    s_det = [_verify_session(r) for r in single]
    b_det = [_verify_session(r) for r in sblp]

    rep = {
        "single_total": len(s_det),
        "single_traces_ok": sum(1 for d in s_det if d["ok"]),
        "sblp_total": len(b_det),
        "sblp_traces_ok": sum(1 for d in b_det if d["ok"]),
        "stop_windows_checked": sum(len(d.get("stop_checks", [])) for d in s_det + b_det),
        "stop_windows_matched": sum(1 for d in s_det + b_det for sc in d.get("stop_checks", []) if sc.get("match")),
        "single_details": s_det,
        "sblp_details": b_det,
    }
    (OUT / "replay_verification.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"REPLAY VERIFICATION: single={rep['single_traces_ok']}/{rep['single_total']} sblp={rep['sblp_traces_ok']}/{rep['sblp_total']} stops={rep['stop_windows_matched']}/{rep['stop_windows_checked']}")
    if rep["single_traces_ok"] != rep["single_total"] or rep["sblp_traces_ok"] != rep["sblp_total"]:
        for d in s_det + b_det:
            if not d["ok"]:
                print("  MISMATCH:", d)


if __name__ == "__main__":
    main()
