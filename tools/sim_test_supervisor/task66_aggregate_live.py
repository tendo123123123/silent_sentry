#!/usr/bin/env python3
"""Task 66 — Aggregate live P5 H0–H10 trial JSONs into reproducible CSV evidence.

Regenerates (without duplicates):
  - four_wheel_validity.csv   (historical Gamma J3 + live beta H0–H10)
  - physical_rest_verification.csv (live beta H0–H10)
  - gate_active_motion.csv    (Task 65 M0–M8 reanalysis + live beta H0–H10)
  - three_robot_stream_integrity.csv (alpha zombie blocker + clean beta/gamma)
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task66_audit_and_hygiene as t66a
import task66_p6_reanalysis as t66p6

REPO = Path(__file__).resolve().parents[2]
D66 = REPO / "docs/validation/task66_sensor_integrity_and_motion_controls"
P5_DIR = D66 / "runs/p5_motion_controls"

WHEEL_LABELS = [
    ("FL", "base_front_left_wheel_joint"),
    ("FR", "base_front_right_wheel_joint"),
    ("BL", "base_back_left_wheel_joint"),
    ("BR", "base_back_right_wheel_joint"),
]


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    # 1. Historical Gamma four-wheel rows
    fw_rows = t66a.run_p4_historical_wheels()

    # 2. Task 65 M0–M8 gate_active_motion rows
    t66p6.main()
    ga_rows = list(csv.DictReader((D66 / "gate_active_motion.csv").open()))

    # 3. Live beta trials from runs/p5_motion_controls/*/trial_compact.json
    rest_rows: list[dict] = []
    trial_paths = sorted(P5_DIR.glob("*/trial_compact.json"))
    for tp in trial_paths:
        d = json.loads(tp.read_text())
        s = d["summary"]
        tid = s["trial_id"]
        wh_map = d.get("wheel_audit", {}).get("wheels", {})
        for lbl, jname in WHEEL_LABELS:
            w = wh_map.get(jname, {})
            if "pos_delta_rad" in w:
                cls = "FROZEN" if w.get("frozen") else ("ROTATING_NORMALLY" if float(w["abs_int_rad"]) > 1.0 else "NEAR_ZERO_ROTATION")
                fw_rows.append({
                    "source": f"live_beta_{tid}",
                    "window": s["fixture"],
                    "start_s": round(float(d["t_cmd_start"]), 2),
                    "end_s": round(float(d["t_cmd_end"]), 2),
                    "gt_path_m": s["gt_path_m"],
                    "wheel": lbl,
                    "joint_name": jname,
                    "n_samples": w.get("n_valid", 0),
                    "missing_samples": w.get("missing", 0),
                    "valid_dt_s": round(float(d["t_rec_end"]) - float(d["t_cmd_start"]), 2),
                    "nonzero_samples": -1,
                    "signed_int_rad": round(float(w["signed_int_rad"]), 4),
                    "abs_int_rad": round(float(w["abs_int_rad"]), 4),
                    "pos_int_rad": "",
                    "neg_int_rad": "",
                    "max_abs_rad_s": "",
                    "max_zero_dur_s": round(float(w.get("max_zero_dur_s", 0.0)), 3),
                    "pos_unwrapped_rad": round(float(w["pos_delta_rad"]), 4),
                    "vel_vs_pos_diff_rad": round(float(w["vel_vs_pos_diff_rad"]), 4),
                    "classification": cls,
                })

        rest = d.get("rest", {})
        rest_rows.append({
            "trial_id": tid,
            "fixture": s["fixture"],
            "verified": bool(rest.get("verified", False)),
            "status": rest.get("status", "UNKNOWN"),
            "joint_dur_s": float(rest.get("joint_dur_s", 0.0)),
            "min_req_s": 1.0,
            "gt_path_m": s["gt_path_m"],
        })

        ga_rows.append({
            "source": f"live_beta_{tid}",
            "fixture": tid,
            "physical_class": s["classification"],
            "whole_fixture_gt_m": s["gt_path_m"],
            "matched_gate_active_gt_m": s["gate_active_gt_m"],
            "matched_gate_active_dur_s": s["gate_active_dur_s"],
            "sup_input_disp_m": s["sup_input_m"],
            "n_gate_intervals_5hz": s["gate_act_transitions"],
            "diag_resolution_note": "edge_triggered_plus_5Hz_diag",
        })

    _write_csv(D66 / "four_wheel_validity.csv", fw_rows)
    _write_csv(D66 / "physical_rest_verification.csv", rest_rows)
    _write_csv(D66 / "gate_active_motion.csv", ga_rows)

    # 4. Three-robot stream integrity status (honest post-run check)
    def _has_ent(b: str) -> str:
        r = subprocess.run(["gz", "topic", "-e", "-n", "1", "-t", "/world/thar_desert/dynamic_pose/info"], capture_output=True, text=True, timeout=6.0)
        return "PRESENT" if f'name: "{b}"' in r.stdout else "ABSENT"

    def _imu_pubs(b: str) -> int:
        r = subprocess.run(["gz", "topic", "-i", "-t", f"/{b}/imu"], capture_output=True, text=True, timeout=5.0)
        in_p, cnt = False, 0
        for ln in r.stdout.splitlines():
            if ln.startswith("Publishers"): in_p = True; continue
            if ln.startswith("Subscribers") or ln.startswith("No publishers"): in_p = False; continue
            if in_p and "tcp://" in ln and "gz.msgs.IMU" in ln: cnt += 1
        return cnt

    tr_rows = [
        {
            "robot": "alpha", "status": "BLOCKED_ZOMBIE_ORPHAN",
            "native_imu_pubs": _imu_pubs("alpha"), "dynamic_pose": _has_ent("alpha"),
            "ros_imu_clean": "BLOCKED", "odom_ts_measured": "False",
            "note": "Orphan entity id=34116 persists with active /alpha/imu emission; authorized thar_desert restart required.",
        },
        {
            "robot": "beta", "status": "VERIFIED_CLEAN_SINGLE_AND_DUAL",
            "native_imu_pubs": _imu_pubs("beta"), "dynamic_pose": _has_ent("beta"),
            "ros_imu_clean": "True (0 dup / 0 rev after PID 4023450 cleanup)", "odom_ts_measured": "True (P3 1bot & 2bot)",
            "note": f"Completed {len(trial_paths)} independent H0-H10 trials post-cleanup; absent post-run.",
        },
        {
            "robot": "gamma", "status": "VERIFIED_CLEAN_DUAL_ONLY",
            "native_imu_pubs": _imu_pubs("gamma"), "dynamic_pose": _has_ent("gamma"),
            "ros_imu_clean": "True (clean in 2bot_beta_gamma P3)", "odom_ts_measured": "True (P3 2bot)",
            "note": "3-robot simultaneous control deferred pending authorized thar_desert restart clearing alpha.",
        },
    ]
    _write_csv(D66 / "three_robot_stream_integrity.csv", tr_rows)
    print(f"Aggregated {len(trial_paths)} live trials -> four_wheel_validity({len(fw_rows)}), rest({len(rest_rows)}), gate_active({len(ga_rows)}), three_robot(3)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
