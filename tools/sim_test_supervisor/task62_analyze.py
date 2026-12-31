#!/usr/bin/env python3
"""Task 62 P2/P3/P4: Full physical rest evaluation, stationary vs moving interval
error attribution, coordinate frame audit, and fresh Replay v21 sweep.

NEVER modifies historical Task 17-61 artifacts! Zero hardcoded experimental outcomes.
"""
from __future__ import annotations

import bisect
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
T60_RUNS = REPO / "docs/validation/task60_terrain_mobility_and_patrol_reliability/runs"
OUT = REPO / "docs/validation/task62_localization_error_attribution"
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task60_measurement import bracketed_pose_ns, dedup_pose_records_ns  # noqa: E402
from task62_measurement import (  # noqa: E402
    HIGH_ERROR_TARGETS,
    LOW_ERROR_CONTROLS,
    classify_motion_strict,
    classify_target_role,
    evaluate_physical_rest_strict,
    is_finite_num,
    wrap_angle_rad,
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _state_at_s(tl: list[Any], t_s: float) -> str:
    st = "UNKNOWN"
    for t, s in tl:
        if float(t) <= t_s:
            st = str(s)
        else:
            break
    return st


def _gt_xy_yaw_at_ns(dp: list[dict[str, Any]], ds: list[int], t_ns: int) -> tuple[float, float, float] | None:
    bp = bracketed_pose_ns(dp, ds, t_ns)
    if not bp["valid"]:
        return None
    idx = min(max(bisect.bisect_left(ds, t_ns), 0), len(dp) - 1)
    return float(bp["x"]), float(bp["y"]), float(dp[idx].get("yaw", 0.0))


def _segment_intervals(samples: list[dict[str, Any]], state_name: str, min_dur_s: float = 2.0) -> list[list[dict[str, Any]]]:
    ivs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for s in samples:
        if s["motion"] == state_name:
            if cur and (s["t_s"] - cur[-1]["t_s"]) > 1.5:
                if (cur[-1]["t_s"] - cur[0]["t_s"]) >= min_dur_s:
                    ivs.append(cur)
                cur = []
            cur.append(s)
        else:
            if cur:
                if (cur[-1]["t_s"] - cur[0]["t_s"]) >= min_dur_s:
                    ivs.append(cur)
                cur = []
    if cur and (cur[-1]["t_s"] - cur[0]["t_s"]) >= min_dur_s:
        ivs.append(cur)
    return ivs


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = []
    for cdir in sorted(T60_RUNS.glob("T60_campaign_*")):
        for sd in sorted(p for p in cdir.iterdir() if p.is_dir() and (p / "summary.json").exists()):
            sessions.append(sd)

    stop_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []
    mov_rows: list[dict[str, Any]] = []
    attr_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    v21_all: dict[str, Any] = {}

    for sd in sessions:
        sname = sd.name
        summ = json.loads((sd / "summary.json").read_text())
        mw = summ.get("mission_window_ns") or {}
        ws_ns = int(mw.get("mission_start_ns", 0))
        we_ns = int(mw.get("mission_end_ns", 0))
        ws_s, we_s = ws_ns * 1e-9, we_ns * 1e-9

        # Fresh Replay v21 subprocess (never cached!)
        pv = subprocess.run([sys.executable, str(REPO / "tools/sim_test_supervisor/task62_replay_v21.py"), str(sd)], capture_output=True, text=True)
        try:
            v21_all[sname] = json.loads(pv.stdout)
        except Exception:
            v21_all[sname] = {"overall_verdict": "FAIL", "ok": False, "raw_err": pv.stderr[:200]}

        for b in summ["expected_robots"]:
            tr = json.loads((sd / f"{b}_trace.json").read_text())
            pp = sd / f"{b}_pose.jsonl"
            dp, ds = dedup_pose_records_ns([json.loads(l) for l in pp.read_text().splitlines() if l.strip()])
            sr = tr.get("final_stop_request_sim_s")
            sr_ns = int(round(float(sr) * 1e9)) if is_finite_num(sr) else 0
            st = evaluate_physical_rest_strict(dp, ds, sr_ns, tr.get("wheel_mag_hist") or [])
            stop_rows.append({
                "session": sname, "robot": b,
                "mode": "diagnostic" if sname.startswith("BETA") else "fleet",
                "stop_req_s": round(float(sr), 3) if is_finite_num(sr) else None,
                "verified": int(bool(st["verified"])),
                "classification": st["classification"],
                "reason": st.get("reason"),
                "post_wheel_samples": st.get("post_wheel_samples"),
                "contiguous_end_s": st.get("contiguous_end_s"),
                "had_later_wheel_gap": int(bool(st.get("had_later_wheel_gap", False))),
                "max_exc_m": st.get("max_exc_m"),
                "net_disp_m": st.get("net_disp_m"),
                "max_yaw_rad": st.get("max_yaw_rad"),
                "max_w_rad_s": st.get("max_w"),
                "max_gap_s": st.get("max_gap_s"),
            })

            # P3 & P4 on ALL 18 fleet robot-runs
            if sname.startswith("BETA"):
                continue
            role = classify_target_role(sname, b)
            tl = tr.get("state_timeline") or []
            tfp = tr.get("tf_provenance") or []
            wh = [(float(r[0]), abs(float(r[1]))) for r in (tr.get("wheel_mag_hist") or []) if len(r) >= 2 and is_finite_num(r[0]) and is_finite_num(r[1])]
            wt_list = [r[0] for r in wh]

            # Build per-TF aligned observation records with STRICT MOVING/STATIONARY/UNKNOWN
            samples: list[dict[str, Any]] = []
            n_mov = n_stat = n_unk = 0
            for x in tfp:
                if not is_finite_num(x.get("requested_sim_s")):
                    continue
                t_s = float(x["requested_sim_s"])
                if not (ws_s <= t_s <= we_s):
                    continue
                t_ns = int(round(t_s * 1e9))
                g = _gt_xy_yaw_at_ns(dp, ds, t_ns)
                if g is None or not (is_finite_num(x.get("x")) and is_finite_num(x.get("y"))):
                    samples.append({"t_s": t_s, "motion": "UNKNOWN", "err_m": None, "gx": None, "gy": None, "ex": None, "ey": None, "mode": x.get("mode"), "state": _state_at_s(tl, t_s)})
                    n_unk += 1
                    continue
                ms = classify_motion_strict(dp, ds, t_ns)
                if ms["state"] == "MOVING": n_mov += 1
                elif ms["state"] == "STATIONARY": n_stat += 1
                else: n_unk += 1
                err = math.hypot(float(x["x"]) - g[0], float(x["y"]) - g[1])
                samples.append({
                    "t_s": t_s, "motion": ms["state"], "err_m": err,
                    "gx": g[0], "gy": g[1], "ex": float(x["x"]), "ey": float(x["y"]),
                    "mode": x.get("mode"), "state": _state_at_s(tl, t_s),
                })

            # Segment STATIONARY & MOVING intervals (>= 2.0 s)
            stat_ivs = _segment_intervals(samples, "STATIONARY", min_dur_s=2.0)
            mov_ivs = _segment_intervals(samples, "MOVING", min_dur_s=2.0)
            stat_accum_total = 0.0
            stat_max_accum = 0.0
            stat_max_wheel = 0.0
            mov_accum_total = 0.0
            for idx, iv in enumerate(stat_ivs):
                t0, t1 = iv[0]["t_s"], iv[-1]["t_s"]
                x0, y0 = iv[0]["gx"], iv[0]["gy"]
                gt_net = math.hypot(iv[-1]["gx"] - x0, iv[-1]["gy"] - y0)
                gt_exc = max(math.hypot(s["gx"] - x0, s["gy"] - y0) for s in iv)
                est_disp = sum(math.hypot(iv[k]["ex"] - iv[k - 1]["ex"], iv[k]["ey"] - iv[k - 1]["ey"]) for k in range(1, len(iv)))
                e_in, e_out = iv[0]["err_m"], iv[-1]["err_m"]
                e_max = max(s["err_m"] for s in iv)
                de = e_out - e_in
                stat_accum_total += max(0.0, de)
                stat_max_accum = max(stat_max_accum, de)
                lo = bisect.bisect_left(wt_list, t0)
                hi = bisect.bisect_right(wt_list, t1)
                w_seg = [wh[k][1] for k in range(lo, hi)]
                w_max = max(w_seg) if w_seg else None
                w_mean = float(np.mean(w_seg)) if w_seg else None
                if w_max is not None:
                    stat_max_wheel = max(stat_max_wheel, w_max)
                stat_rows.append({
                    "session": sname, "robot": b, "role": role, "interval_idx": idx,
                    "start_s": round(t0 - ws_s, 2), "end_s": round(t1 - ws_s, 2), "dur_s": round(t1 - t0, 2),
                    "gt_net_disp_m": round(gt_net, 4), "gt_max_exc_m": round(gt_exc, 4),
                    "est_path_m": round(est_disp, 3),
                    "err_entry_m": round(e_in, 4), "err_exit_m": round(e_out, 4),
                    "err_max_m": round(e_max, 4), "err_delta_m": round(de, 4),
                    "wheel_mean_rad_s": round(w_mean, 4) if w_mean is not None else None,
                    "wheel_max_rad_s": round(w_max, 4) if w_max is not None else None,
                    "n_exact_tf": sum(1 for s in iv if s["mode"] == "exact"),
                    "n_fallback_tf": sum(1 for s in iv if s["mode"] == "fallback"),
                    "mission_states": "|".join(sorted({s["state"] for s in iv})),
                })

            for idx, iv in enumerate(mov_ivs):
                t0, t1 = iv[0]["t_s"], iv[-1]["t_s"]
                gt_path = sum(math.hypot(iv[k]["gx"] - iv[k - 1]["gx"], iv[k]["gy"] - iv[k - 1]["gy"]) for k in range(1, len(iv)))
                est_path = sum(math.hypot(iv[k]["ex"] - iv[k - 1]["ex"], iv[k]["ey"] - iv[k - 1]["ey"]) for k in range(1, len(iv)))
                e_in, e_out = iv[0]["err_m"], iv[-1]["err_m"]
                de = e_out - e_in
                mov_accum_total += max(0.0, de)
                mov_rows.append({
                    "session": sname, "robot": b, "role": role, "interval_idx": idx,
                    "start_s": round(t0 - ws_s, 2), "end_s": round(t1 - ws_s, 2), "dur_s": round(t1 - t0, 2),
                    "gt_path_m": round(gt_path, 3), "est_path_m": round(est_path, 3),
                    "err_entry_m": round(e_in, 4), "err_exit_m": round(e_out, 4),
                    "err_delta_m": round(de, 4),
                })

            valid_errs = [s["err_m"] for s in samples if s["err_m"] is not None]
            mov_errs = [s["err_m"] for s in samples if s["motion"] == "MOVING" and s["err_m"] is not None]
            stat_errs = [s["err_m"] for s in samples if s["motion"] == "STATIONARY" and s["err_m"] is not None]
            full_rmse = round(math.sqrt(sum(e * e for e in valid_errs) / len(valid_errs)), 4) if valid_errs else None
            mov_rmse = round(math.sqrt(sum(e * e for e in mov_errs) / len(mov_errs)), 4) if mov_errs else None
            stat_rmse = round(math.sqrt(sum(e * e for e in stat_errs) / len(stat_errs)), 4) if stat_errs else None
            max_e = round(max(valid_errs), 4) if valid_errs else None
            if max_e is not None and max_e < 5.0:
                attr = "NOMINAL_BOUNDED"
            elif stat_max_accum >= 5.0 and stat_max_wheel > 0.3:
                attr = "ERROR_ACCUMULATED_STATIONARY_WHEELS_SPINNING"
            elif stat_max_accum >= 5.0:
                attr = "ERROR_ACCUMULATED_STATIONARY_LOW_WHEEL"
            elif mov_accum_total > stat_accum_total:
                attr = "ERROR_ACCUMULATED_DURING_MOVING"
            else:
                attr = "UNEXPLAINED_DIVERGENCE"

            attr_rows.append({
                "session": sname, "robot": b, "role": role,
                "n_moving": n_mov, "n_stationary": n_stat, "n_unknown": n_unk,
                "full_rmse_m": full_rmse, "moving_rmse_m": mov_rmse, "stationary_rmse_m": stat_rmse,
                "max_err_m": max_e,
                "stat_pos_accum_m": round(stat_accum_total, 3),
                "stat_max_single_iv_delta_m": round(stat_max_accum, 3),
                "stat_max_wheel_rad_s": round(stat_max_wheel, 4),
                "mov_pos_accum_m": round(mov_accum_total, 3),
                "attribution": attr,
            })

            # P4 Coordinate frame audit: compare naive translation vs yaw-rotated spawn alignment!
            spawn_g = _gt_xy_yaw_at_ns(dp, ds, ws_ns)
            for src_name in ("terra_hist", "odom_hist"):
                hist = tr.get(src_name) or []
                if not (spawn_g and hist and len(hist[-1]) >= 3):
                    continue
                t_end = float(hist[-1][0])
                g_end = _gt_xy_yaw_at_ns(dp, ds, int(round(t_end * 1e9)))
                if not g_end:
                    continue
                lx, ly = float(hist[-1][1]), float(hist[-1][2])
                dx_g, dy_g = g_end[0] - spawn_g[0], g_end[1] - spawn_g[1]
                # Naive (unrotated) error vs SE(2) spawn-yaw-rotated error!
                naive_err = math.hypot(lx - dx_g, ly - dy_g)
                cy, sy = math.cos(spawn_g[2]), math.sin(spawn_g[2])
                wx_rot = cy * lx - sy * ly
                wy_rot = sy * lx + cy * ly
                rot_err = math.hypot(wx_rot - dx_g, wy_rot - dy_g)
                frame_rows.append({
                    "session": sname, "robot": b, "source": src_name,
                    "spawn_yaw_deg": round(math.degrees(spawn_g[2]), 3),
                    "end_t_offset_from_ws_s": round(t_end - ws_s, 2),
                    "naive_unrotated_err_m": round(naive_err, 3),
                    "spawn_yaw_rotated_err_m": round(rot_err, 3),
                    "rotation_diff_m": round(abs(rot_err - naive_err), 3),
                    "frame_consistent_without_rotation": int(abs(rot_err - naive_err) < 0.05),
                })

    _write_csv(OUT / "stop_reconciliation.csv", stop_rows)
    _write_csv(OUT / "stationary_interval_analysis.csv", stat_rows)
    _write_csv(OUT / "moving_interval_analysis.csv", mov_rows)
    _write_csv(OUT / "localization_error_attribution.csv", attr_rows)
    _write_csv(OUT / "coordinate_frame_audit.csv", frame_rows)
    (OUT / "replay_verification.json").write_text(json.dumps(v21_all, indent=2) + "\n")

    print("=== P2 STOP RECONCILIATION (n=21) ===")
    from collections import Counter
    print("  ALL:", dict(Counter(r["classification"] for r in stop_rows)))
    print("  FLEET:", dict(Counter(r["classification"] for r in stop_rows if r["mode"] == "fleet")))
    print("=== P3 LOCALIZATION ERROR ATTRIBUTION (6 high_error + 4 controls) ===")
    for r in attr_rows:
        if r["role"] in ("high_error", "control"):
            print(f"  {r['session']:12s} {r['robot']:5s} [{r['role']:10s}]: mov={r['moving_rmse_m']} stat={r['stationary_rmse_m']} stat_d={r['stat_max_single_iv_delta_m']:+6.2f}m w_stat={r['stat_max_wheel_rad_s']:5.2f} mov_acc={r['mov_pos_accum_m']:5.2f}m -> {r['attribution']}")
    print("=== P4 FRAME ROTATION CHECK (max diff) ===")
    max_rd = max((r["rotation_diff_m"] for r in frame_rows), default=0.0)
    print(f"  rows={len(frame_rows)}, max |rotated - naive| = {max_rd:.3f} m")
    print("=== P5 REPLAY v21 ON ALL 9 T60 SESSIONS ===")
    for k, v in v21_all.items():
        print(f"  {k:14s}: {v['overall_verdict']} { {d: x['status'] for d, x in v.get('verdicts', {}).items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
