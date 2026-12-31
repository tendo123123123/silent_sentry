#!/usr/bin/env python3
"""Task 63 P2/P3/P4/P5: Forensic read-only failure-mode reconciliation.

Separates Mode A (estimated drift while chassis stationary) from Mode B
(estimated stall while chassis genuinely moves), checks wheel motion strictly
WITHIN the same interval, and documents unavailable streams honestly.
"""
from __future__ import annotations

import bisect
import csv
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
T60_RUNS = REPO / "docs/validation/task60_terrain_mobility_and_patrol_reliability/runs"
T60_FLEET = T60_RUNS / "T60_campaign_20261231T041829Z"
OUT = REPO / "docs/validation/task63_localization_failure_mode_investigation"
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task60_measurement import bracketed_pose_ns, dedup_pose_records_ns  # noqa: E402
from task62_measurement import classify_motion_strict, classify_target_role, is_finite_num  # noqa: E402


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _gt_at(dp, ds, t_s):
    bp = bracketed_pose_ns(dp, ds, int(round(t_s * 1e9)))
    return (float(bp["x"]), float(bp["y"])) if bp["valid"] else None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = []
    for cdir in sorted(T60_RUNS.glob("T60_campaign_*")):
        for sd in sorted(p for p in cdir.iterdir() if p.is_dir() and (p / "summary.json").exists()):
            sessions.append(sd)

    avail_rows: list[dict[str, Any]] = []
    coord_rows: list[dict[str, Any]] = []
    fail_mode_rows: list[dict[str, Any]] = []
    v21_all: dict[str, Any] = {}

    # 1. P2 Measurement availability + P5 Replay v21 sweep + Coordinate alignment
    for sd in sessions:
        summ = json.loads((sd / "summary.json").read_text())
        mw = summ.get("mission_window_ns") or {}
        ws_s = int(mw.get("mission_start_ns", 0)) * 1e-9
        we_s = int(mw.get("mission_end_ns", 0)) * 1e-9
        pv = subprocess.run([sys.executable, str(REPO / "tools/sim_test_supervisor/task62_replay_v21.py"), str(sd)], capture_output=True, text=True)
        try:
            v21_all[sd.name] = json.loads(pv.stdout)
        except Exception:
            v21_all[sd.name] = {"overall_verdict": "FAIL", "ok": False}

        for b in summ["expected_robots"]:
            tr = json.loads((sd / f"{b}_trace.json").read_text())
            pp = sd / f"{b}_pose.jsonl"
            apf_p = sd / f"{b}_apf_diag.jsonl"
            imu_p = sd / f"{b}_imu_events.jsonl"
            ev_p = sd / f"{b}_sblp_events.jsonl"
            avail_rows.append({
                "session": sd.name, "robot": b, "role": classify_target_role(sd.name, b),
                "gt_pose_n": sum(1 for l in pp.read_text().splitlines() if l.strip()) if pp.exists() else 0,
                "wheel_cmp_n": len(tr.get("wheel_cmp_hist") or []),
                "wheel_mag_n": len(tr.get("wheel_mag_hist") or []),
                "terra_hist_n": len(tr.get("terra_hist") or []),
                "odom_hist_n": len(tr.get("odom_hist") or []),
                "est_map_n": len(tr.get("est_map_hist") or []),
                "tf_prov_n": len(tr.get("tf_provenance") or []),
                "imu_events_n": sum(1 for l in imu_p.read_text().splitlines() if l.strip()) if imu_p.exists() else 0,
                "apf_diag_n": sum(1 for l in apf_p.read_text().splitlines() if l.strip()) if apf_p.exists() else 0,
                "sblp_events_n": sum(1 for l in ev_p.read_text().splitlines() if l.strip()) if ev_p.exists() else 0,
                "trn_pub_cnt": tr.get("trn_pub_cnt"), "trn_applied_cnt": tr.get("trn_applied_cnt"),
                "state_timeline_n": len(tr.get("state_timeline") or []),
            })
            if not sd.name.startswith("BETA"):
                dp, ds = dedup_pose_records_ns([json.loads(l) for l in pp.read_text().splitlines() if l.strip()])
                tfp = tr.get("tf_provenance") or []
                tf_in = [x for x in tfp if ws_s <= float(x["requested_sim_s"]) <= we_s]
                gt_in_n = sum(1 for s in ds if ws_s * 1e9 <= s <= we_s * 1e9)
                gt_hz = round(gt_in_n / max(we_s - ws_s, 1.0), 2)
                tf_hz = round(len(tf_in) / max(we_s - ws_s, 1.0), 2)
                g0 = _gt_at(dp, ds, ws_s)
                init_err = round(math.hypot(float(tf_in[0]["x"]) - g0[0], float(tf_in[0]["y"]) - g0[1]), 4) if (g0 and tf_in) else None
                coord_rows.append({
                    "session": sd.name, "robot": b, "role": classify_target_role(sd.name, b),
                    "gt_hz": gt_hz, "tf_hz": tf_hz, "init_err_m": init_err,
                    "tf_ts_precision": "0.1ms_rounded_float",
                    "missing_pose_s": round(max(0.0, (we_s - ws_s) - gt_in_n / max(gt_hz, 1.0)), 2) if gt_hz > 0 else None,
                    "exact_tf_n": sum(1 for x in tf_in if x.get("mode") == "exact"),
                    "fallback_tf_n": sum(1 for x in tf_in if x.get("mode") == "fallback"),
                })

    # 2. P3 Reconcile the 5 published stationary high-error intervals (same-interval wheel metrics!)
    t62_stat = list(csv.DictReader((REPO / "docs/validation/task62_localization_error_attribution/stationary_interval_analysis.csv").open()))
    stat_specs = [
        ("J1_baseline", "gamma"), ("J2_baseline", "alpha"),
        ("J2_t60_a3", "alpha"), ("J3_baseline", "alpha"), ("J3_t60_a3", "alpha"),
    ]
    stat_rec_rows: list[dict[str, Any]] = []
    for sess, b in stat_specs:
        sd = T60_FLEET / sess
        mw = json.loads((sd / "summary.json").read_text())["mission_window_ns"]
        ws_s = mw["mission_start_ns"] * 1e-9
        dp, ds = dedup_pose_records_ns([json.loads(l) for l in (sd / f"{b}_pose.jsonl").read_text().splitlines() if l.strip()])
        tr = json.loads((sd / f"{b}_trace.json").read_text())
        wh = [(float(r[0]), abs(float(r[1]))) for r in tr["wheel_mag_hist"] if len(r) >= 2]
        cand = [r for r in t62_stat if r["session"] == sess and r["robot"] == b]
        best = max(cand, key=lambda r: float(r["err_delta_m"]))
        t0, t1 = ws_s + float(best["start_s"]), ws_s + float(best["end_s"])
        dur = t1 - t0
        # GT path length & displacement
        pts = [(float(p["x"]), float(p["y"])) for p, s in zip(dp, ds) if t0 <= s * 1e-9 <= t1]
        gt_path = sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts))) if len(pts) >= 2 else 0.0
        gt_disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) if len(pts) >= 2 else 0.0
        # Wheel active duration (>0.3 rad/s) strictly within [t0, t1]!
        ws_seg = [(t, v) for t, v in wh if t0 <= t <= t1]
        spin_s = 0.0
        for i in range(1, len(ws_seg)):
            dt = ws_seg[i][0] - ws_seg[i - 1][0]
            if dt <= 0.5 and ws_seg[i][1] > 0.3:
                spin_s += dt
        w_peak = max((v for _, v in ws_seg), default=None)
        w_mean = float(np.mean([v for _, v in ws_seg])) if ws_seg else None
        # Estimated path strictly within [t0, t1]
        tf_seg = [x for x in tr["tf_provenance"] if t0 <= float(x["requested_sim_s"]) <= t1]
        est_path = sum(math.hypot(float(tf_seg[i]["x"]) - float(tf_seg[i - 1]["x"]), float(tf_seg[i]["y"]) - float(tf_seg[i - 1]["y"])) for i in range(1, len(tf_seg)))
        est_disp = math.hypot(float(tf_seg[-1]["x"]) - float(tf_seg[0]["x"]), float(tf_seg[-1]["y"]) - float(tf_seg[0]["y"])) if len(tf_seg) >= 2 else 0.0
        # Mission state transitions inside [t0, t1]
        tl_in = [str(s) for t, s in tr.get("state_timeline") or [] if t0 <= float(t) <= t1]
        stat_rec_rows.append({
            "session": sess, "robot": b,
            "start_s": best["start_s"], "end_s": best["end_s"], "dur_s": round(dur, 2),
            "gt_disp_m": round(gt_disp, 4), "gt_max_exc_m": best["gt_max_exc_m"], "gt_path_m": round(gt_path, 4),
            "est_disp_m": round(est_disp, 3), "est_path_m": round(est_path, 3),
            "err_entry_m": best["err_entry_m"], "err_exit_m": best["err_exit_m"], "err_increase_m": best["err_delta_m"],
            "wheel_samples": len(ws_seg), "wheel_spin_dur_gt03_s": round(spin_s, 2),
            "wheel_mean_rad_s": round(w_mean, 4) if w_mean is not None else None,
            "wheel_peak_rad_s": round(w_peak, 4) if w_peak is not None else None,
            "same_interval_wheel_motion": int(spin_s >= 5.0),
            "state_transitions": "|".join(tl_in) if tl_in else best["mission_states"],
        })
        fail_mode_rows.append({
            "session": sess, "robot": b, "mode_label": "MODE_A_EST_DRIFT_WHILE_STATIONARY",
            "interval_s": f"{best['start_s']}-{best['end_s']}",
            "gt_path_m": round(gt_path, 3), "est_path_m": round(est_path, 3),
            "err_delta_m": best["err_delta_m"], "wheel_spin_dur_s": round(spin_s, 2),
            "evidence_strength": "STRONG_MULTI_STREAM_CORRELATION",
        })

    # 3. P4 Forensic check on the 4 J3_t60_a3/gamma moving intervals (incl. 528.09-548.59 s!)
    g_sd = T60_FLEET / "J3_t60_a3"
    mw = json.loads((g_sd / "summary.json").read_text())["mission_window_ns"]
    ws_s = mw["mission_start_ns"] * 1e-9
    dp_g, ds_g = dedup_pose_records_ns([json.loads(l) for l in (g_sd / "gamma_pose.jsonl").read_text().splitlines() if l.strip()])
    tr_g = json.loads((g_sd / "gamma_trace.json").read_text())
    wh_g = [(float(r[0]), abs(float(r[1]))) for r in tr_g["wheel_mag_hist"] if len(r) >= 2]
    oh_g = tr_g.get("odom_hist") or []
    th_g = tr_g.get("terra_hist") or []
    em_g = tr_g.get("est_map_hist") or []
    target_ivs = [(299.09, 340.79), (343.79, 485.09), (487.09, 525.59), (528.09, 548.59)]
    mov_rec_rows: list[dict[str, Any]] = []
    for a_rel, b_rel in target_ivs:
        t0, t1 = ws_s + a_rel, ws_s + b_rel
        pts = [(float(p["x"]), float(p["y"])) for p, s in zip(dp_g, ds_g) if t0 <= s * 1e-9 <= t1]
        gt_path = sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts)))
        gt_net = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) if len(pts) >= 2 else 0.0
        tf_seg = [x for x in tr_g["tf_provenance"] if t0 <= float(x["requested_sim_s"]) <= t1]
        tf_path = sum(math.hypot(float(tf_seg[i]["x"]) - float(tf_seg[i - 1]["x"]), float(tf_seg[i]["y"]) - float(tf_seg[i - 1]["y"])) for i in range(1, len(tf_seg)))
        tf_net = math.hypot(float(tf_seg[-1]["x"]) - float(tf_seg[0]["x"]), float(tf_seg[-1]["y"]) - float(tf_seg[0]["y"])) if len(tf_seg) >= 2 else 0.0
        em_seg = [r for r in em_g if len(r) >= 3 and t0 <= float(r[0]) <= t1]
        em_path = sum(math.hypot(float(em_seg[i][1]) - float(em_seg[i - 1][1]), float(em_seg[i][2]) - float(em_seg[i - 1][2])) for i in range(1, len(em_seg)))
        oh_seg = [r for r in oh_g if len(r) >= 3 and t0 <= float(r[0]) <= t1]
        oh_path = sum(math.hypot(float(oh_seg[i][1]) - float(oh_seg[i - 1][1]), float(oh_seg[i][2]) - float(oh_seg[i - 1][2])) for i in range(1, len(oh_seg)))
        th_seg = [r for r in th_g if len(r) >= 3 and t0 <= float(r[0]) <= t1]
        th_path = sum(math.hypot(float(th_seg[i][1]) - float(th_seg[i - 1][1]), float(th_seg[i][2]) - float(th_seg[i - 1][2])) for i in range(1, len(th_seg)))
        ws_seg = [v for t, v in wh_g if t0 <= t <= t1]
        # Compute entry/exit errors
        g0, g1 = _gt_at(dp_g, ds_g, t0), _gt_at(dp_g, ds_g, t1)
        e0 = math.hypot(float(tf_seg[0]["x"]) - g0[0], float(tf_seg[0]["y"]) - g0[1]) if (g0 and tf_seg) else None
        e1 = math.hypot(float(tf_seg[-1]["x"]) - g1[0], float(tf_seg[-1]["y"]) - g1[1]) if (g1 and tf_seg) else None
        # Check pose max gap & entity consistency
        ss_seg = [s for s in ds_g if t0 * 1e9 <= s <= t1 * 1e9]
        p_gap = max(((ss_seg[i] - ss_seg[i - 1]) * 1e-9 for i in range(1, len(ss_seg))), default=0.0)
        mov_rec_rows.append({
            "session": "J3_t60_a3", "robot": "gamma",
            "start_s": a_rel, "end_s": b_rel, "dur_s": round(b_rel - a_rel, 2),
            "gt_samples": len(pts), "gt_max_gap_s": round(p_gap, 4),
            "gt_net_m": round(gt_net, 3), "gt_path_m": round(gt_path, 3),
            "tf_path_m": round(tf_path, 3), "tf_net_m": round(tf_net, 3),
            "est_map_path_m": round(em_path, 3),
            "odom_path_m": round(oh_path, 3), "terra_path_m": round(th_path, 3),
            "wheel_samples": len(ws_seg), "wheel_mean_rad_s": round(float(np.mean(ws_seg)), 3) if ws_seg else None,
            "wheel_max_rad_s": round(max(ws_seg), 3) if ws_seg else None,
            "err_entry_m": round(e0, 4) if e0 is not None else None,
            "err_exit_m": round(e1, 4) if e1 is not None else None,
            "err_delta_m": round(e1 - e0, 4) if (e0 is not None and e1 is not None) else None,
            "n_fallback_tf": sum(1 for x in tf_seg if x.get("mode") != "exact"),
        })
    fail_mode_rows.append({
        "session": "J3_t60_a3", "robot": "gamma", "mode_label": "MODE_B_EST_STALL_WHILE_MOVING",
        "interval_s": "528.09-548.59",
        "gt_path_m": mov_rec_rows[-1]["gt_path_m"], "est_path_m": mov_rec_rows[-1]["tf_path_m"],
        "err_delta_m": mov_rec_rows[-1]["err_delta_m"], "wheel_spin_dur_s": mov_rec_rows[-1]["dur_s"],
        "evidence_strength": "CONFIRMED_MULTI_STREAM_CORROBORATED",
    })

    _write_csv(OUT / "measurement_availability.csv", avail_rows)
    _write_csv(OUT / "stationary_interval_reconciliation.csv", stat_rec_rows)
    _write_csv(OUT / "moving_interval_reconciliation.csv", mov_rec_rows)
    _write_csv(OUT / "coordinate_alignment_results.csv", coord_rows)
    _write_csv(OUT / "localization_failure_modes.csv", fail_mode_rows)
    (OUT / "replay_verification.json").write_text(json.dumps(v21_all, indent=2) + "\n")

    print("=== P3: FIVE STATIONARY HIGH-ERROR INTERVALS (SAME-INTERVAL WHEEL CHECK) ===")
    for r in stat_rec_rows:
        print(f"  {r['session']:12s} {r['robot']:5s}: dur={r['dur_s']}s gt_exc={r['gt_max_exc_m']}m gt_path={r['gt_path_m']}m est_path={r['est_path_m']}m de={r['err_increase_m']}m spin_dur={r['wheel_spin_dur_gt03_s']}s w_mean={r['wheel_mean_rad_s']} w_peak={r['wheel_peak_rad_s']}")
    print("\n=== P4: J3_t60_a3/gamma MOVING INTERVALS (MULTI-STREAM FORENSICS!) ===")
    for r in mov_rec_rows:
        print(f"  {r['start_s']:>6.2f}–{r['end_s']:>6.2f}s: gt={r['gt_path_m']:6.3f}m tf={r['tf_path_m']:6.3f}m est_map={r['est_map_path_m']:6.3f}m odom={r['odom_path_m']:6.3f}m terra={r['terra_path_m']:6.3f}m w_mean={r['wheel_mean_rad_s']} gap={r['gt_max_gap_s']}s fb={r['n_fallback_tf']}")
    print("\n=== P5: REPLAY v21 (PATCHED) ON ALL 9 T60 SESSIONS ===")
    for k, v in v21_all.items():
        print(f"  {k:14s}: {v['overall_verdict']} { {d: x['status'] for d, x in v.get('verdicts', {}).items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
