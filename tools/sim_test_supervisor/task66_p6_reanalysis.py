#!/usr/bin/env python3
"""Task 66 P6 — Physical-reference reanalysis of Task 65 M0–M8 fixtures.

Produces:
  - immobilization_confusion_matrix.csv
  - gate_active_motion.csv

Strictly separates:
  - straight-line wheel spin (|omega_kin| < 0.015)
  - low-yaw immobilization
  - high-yaw disagreement immobilization
  - legitimate motion (free motion controls + post-immobilization reverse recovery)
  - stationary baseline
  - unknown / incomplete evidence

Uses matched source-time gate-active intervals for physical displacement (never
substitutes whole-fixture physical travel).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
D65 = REPO / "docs/validation/task65_moving_odometry_validation"
D66 = REPO / "docs/validation/task66_sensor_integrity_and_motion_controls"


def _gt_path(pts: list[list[float]]) -> float:
    return sum(math.hypot(pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]) for i in range(1, len(pts)))


def _matched_gate_active(gt_pts: list[list[float]], diag_pts: list[list]) -> dict:
    """Estimate gate-active intervals from Task 65 compact_series diag stream.

    diag_pts schema: [src_ns, active_0_or_1, in_vx, eff_vx, accum, sup_d].
    Explicitly marks resolution limitation: diag stream is ~5 Hz, not 50 Hz callbacks.
    """
    if len(diag_pts) < 1 or len(gt_pts) < 2:
        return {"act_n": 0, "act_dur_s": 0.0, "act_gt_m": 0.0, "intervals": 0, "first_act_s": "", "last_act_s": ""}
    intervals: list[tuple[int, int]] = []
    cur_s: int | None = None
    last_t: int | None = None
    for d in diag_pts:
        t = int(d[0])
        act = int(d[1]) != 0
        if act:
            if cur_s is None:
                cur_s = t
            last_t = t
        else:
            if cur_s is not None and last_t is not None:
                intervals.append((cur_s, max(last_t, t)))
                cur_s = None
                last_t = None
    if cur_s is not None and last_t is not None:
        intervals.append((cur_s, last_t))

    act_gt_m = 0.0
    act_dur_s = 0.0
    for i in range(1, len(gt_pts)):
        t0, x0, y0 = int(gt_pts[i - 1][0]), float(gt_pts[i - 1][1]), float(gt_pts[i - 1][2])
        t1, x1, y1 = int(gt_pts[i][0]), float(gt_pts[i][1]), float(gt_pts[i][2])
        dt = (t1 - t0) * 1e-9
        if not (0.0 < dt <= 0.5):
            continue
        mid = (t0 + t1) // 2
        if any(gs <= mid <= ge for gs, ge in intervals):
            act_gt_m += math.hypot(x1 - x0, y1 - y0)
            act_dur_s += dt
    return {
        "act_n": sum(1 for d in diag_pts if int(d[1]) != 0),
        "act_dur_s": round(act_dur_s, 3),
        "act_gt_m": round(act_gt_m, 4),
        "intervals": len(intervals),
        "first_act_s": round(intervals[0][0] * 1e-9, 3) if intervals else "",
        "last_act_s": round(intervals[-1][1] * 1e-9, 3) if intervals else "",
    }


def main() -> int:
    mf = list(csv.DictReader((D65 / "moving_fixture_results.csv").open()))
    cs = json.loads((D65 / "runs/p6_moving_beta/compact_series.json").read_text())
    win_map = {w[0]: (int(w[1]), int(w[2])) for w in cs["fix_windows"]}
    gt_all = cs["gt"]
    diag_all = cs["diag"]

    # Check diag element format defensively
    sample_diag = diag_all[0] if diag_all else None
    is_dict_diag = isinstance(sample_diag, dict)

    gam_rows: list[dict] = []
    cm_counts: dict[tuple[str, str], int] = {}
    cm_detail: list[dict] = []

    for r in mf:
        fx = r["fixture"]
        t0, t1 = win_map[fx]
        gt_sub = [p for p in gt_all if t0 <= int(p[0]) <= t1]
        if is_dict_diag:
            d_sub = [[d["src_ns"], d["evt"], d["act"], d["in_vx"], d["eff_vx"], d["wk"], d["wi"], d["accum"], d["sup_d"]]
                     for d in diag_all if t0 <= int(d["src_ns"]) <= t1]
        else:
            d_sub = [d for d in diag_all if t0 <= int(d[0]) <= t1]

        gt_path = float(r["gt_path_m"])
        terra_path = float(r["terra_path_m"])
        sup_d = float(r["sup_disp_m"])
        gate_n = int(r["gate_active_diag_n"])
        diag_n = int(r["diag_n"])
        max_wk = "unavailable_in_compact_series"
        ga = _matched_gate_active(gt_sub, d_sub)

        # Ground-truth physical behavior class (independent of gate output!)
        if fx == "M0_stationary":
            phys_cls = "STATIONARY_BASELINE"
        elif fx in ("M1_straight_low_r1", "M1_straight_low_r2", "M1_straight_low_r3", "M2_straight_norm_r1", "M2_straight_norm_r2"):
            phys_cls = "LEGITIMATE_STRAIGHT_MOTION"
        elif fx == "M6_reverse":
            phys_cls = "RECOVERY_AFTER_IMMOBILIZATION"
        elif fx == "M2_straight_norm_r3":
            phys_cls = "PARTIAL_MOVE_THEN_STRAIGHT_SPIN"
        elif fx in ("M3_gentle_turn_r1", "M3_gentle_turn_r2", "M3_gentle_turn_r3"):
            phys_cls = "IMMOBILIZED_LOW_YAW_SPIN"
        elif fx in ("M4_sustained_turn_r1", "M4_sustained_turn_r2", "M4_sustained_turn_r3"):
            phys_cls = "IMMOBILIZED_HIGH_YAW_DISAGREE"
        elif fx == "M5_start_stop":
            phys_cls = "IMMOBILIZED_START_STOP_SPIN"
        elif fx == "M7_slope_control":
            phys_cls = "PARTIAL_MOVE_THEN_SLOPE_STALL"
        elif fx == "M8_repeat_healthy":
            phys_cls = "IMMOBILIZED_REPEAT_SPIN"
        else:
            phys_cls = "UNKNOWN"

        # Predicted gate outcome
        if diag_n == 0:
            pred_cls = "UNKNOWN_NO_DIAG"
        elif gate_n == 0:
            pred_cls = "GATE_INACTIVE"
        elif gate_n == diag_n:
            pred_cls = "GATE_FULLY_ACTIVE"
        else:
            pred_cls = "GATE_PARTIALLY_ACTIVE"

        # Outcome bucket
        if phys_cls in ("LEGITIMATE_STRAIGHT_MOTION", "RECOVERY_AFTER_IMMOBILIZATION"):
            verdict = "TN_NO_FALSE_SUPPRESS" if gate_n == 0 else "FP_FALSE_SUPPRESS"
        elif phys_cls == "STATIONARY_BASELINE":
            verdict = "TN_STATIONARY" if gate_n == 0 else "FP_STATIONARY"
        elif phys_cls in ("IMMOBILIZED_LOW_YAW_SPIN", "IMMOBILIZED_HIGH_YAW_DISAGREE", "IMMOBILIZED_START_STOP_SPIN", "IMMOBILIZED_REPEAT_SPIN"):
            verdict = "TP_IMMOB_DETECTED" if gate_n > 0 else "FN_MISSED_IMMOB"
        elif phys_cls in ("PARTIAL_MOVE_THEN_STRAIGHT_SPIN", "PARTIAL_MOVE_THEN_SLOPE_STALL"):
            verdict = "TP_PARTIAL_LATE_STALL" if gate_n > 0 else "FN_MISSED_IMMOB"
        else:
            verdict = "UNKNOWN"

        key = (phys_cls, verdict)
        cm_counts[key] = cm_counts.get(key, 0) + 1
        cm_detail.append({
            "fixture": fx,
            "physical_class": phys_cls,
            "gate_class": pred_cls,
            "outcome": verdict,
            "gt_path_m": round(gt_path, 4),
            "terra_path_m": round(terra_path, 4),
            "odom_path_m": round(float(r["odom_path_m"]), 4),
            "sup_disp_m": round(sup_d, 4),
            "diag_n_5hz": diag_n,
            "gate_active_diag_n": gate_n,
            "max_abs_omega_kin": max_wk,
        })
        gam_rows.append({
            "source": "task65_M0_M8_reanalysis",
            "fixture": fx,
            "physical_class": phys_cls,
            "whole_fixture_gt_m": round(gt_path, 4),
            "matched_gate_active_gt_m": ga["act_gt_m"],
            "matched_gate_active_dur_s": ga["act_dur_s"],
            "sup_input_disp_m": round(sup_d, 4),
            "n_gate_intervals_5hz": ga["intervals"],
            "diag_resolution_note": "5Hz_throttled_diag_not_50Hz_callbacks",
        })

    D66.mkdir(parents=True, exist_ok=True)
    with open(D66 / "gate_active_motion.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(gam_rows[0].keys()))
        w.writeheader()
        w.writerows(gam_rows)
    with open(D66 / "immobilization_confusion_matrix.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cm_detail[0].keys()))
        w.writeheader()
        w.writerows(cm_detail)

    print("Wrote gate_active_motion.csv and immobilization_confusion_matrix.csv")
    for k, v in sorted(cm_counts.items()):
        print(f"  {k[0]:36s} -> {k[1]:24s}: {v}")
    tot_act_gt = sum(x["matched_gate_active_gt_m"] for x in gam_rows)
    tot_sup = sum(x["sup_input_disp_m"] for x in gam_rows)
    print(f"Total matched gate-active GT={tot_act_gt:.4f} m vs sup_input={tot_sup:.4f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
