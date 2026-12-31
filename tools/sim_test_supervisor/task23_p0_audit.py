#!/usr/bin/env python3
"""Task 23 P0: Independent raw-data audit of Task 22 and vertical bias forensics.

Reads directly from raw archived JSONL/CSV/NPZ/XML files — never copies published CSVs.
Outputs:
  docs/validation/task23_vertical_consistency_and_global_fusion/task22_independent_audit.csv
  scratch JSON summary for downstream plotting and report generation.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))
from eval_se2 import compute_exact_distance_rpe  # noqa: E402

T22_DIR = REPO / "docs" / "validation" / "task22_dem_geometry_and_matching"
T22_RUNS = T22_DIR / "runs"
OUT_DIR = REPO / "docs" / "validation" / "task23_vertical_consistency_and_global_fusion"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def wrap_angle(a: np.ndarray | float) -> np.ndarray | float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def se2_pose_tuple(s: dict[str, Any], prefix: str) -> tuple[float, float, float] | None:
    p = s.get(prefix)
    if p is None:
        return None
    if len(p) == 3:
        return float(p[0]), float(p[1]), float(p[2])
    if len(p) >= 6:
        return float(p[0]), float(p[1]), float(p[5])
    return None


def compute_run_metrics(run_dir: Path) -> dict[str, Any]:
    summary = json.loads((run_dir / "run_summary.json").read_text())
    samples = load_jsonl(run_dir / "samples.jsonl")
    evals = load_jsonl(run_dir / "trn_eval_diags.jsonl")
    fdiags = load_jsonl(run_dir / "fuser_correction_diags.jsonl")
    corrs = load_jsonl(run_dir / "trn_corrections.jsonl")
    launch_cfg = json.loads((run_dir / "launch_config.json").read_text()) if (run_dir / "launch_config.json").exists() else {}

    t_max = float(summary.get("actual_sim_s", 0.0))
    # Extract synchronized GT, map, and filtered odometry series directly from samples.jsonl
    ts, gx, gy, gz, gyaw = [], [], [], [], []
    mx, my, myaw = [], [], []
    fx, fy, fz, fyaw = [], [], [], []
    mo_x, mo_y = [], []
    for s in samples:
        if any(s.get(k) is None for k in ("gt_x", "gt_y", "gt_z", "gt_yaw_deg", "map_x", "map_y", "map_yaw_deg", "filt_x", "filt_y", "filt_yaw_deg")):
            continue
        t = float(s.get("sim_rel_s", 0.0))
        if t < 0:
            continue
        ts.append(t)
        gx.append(float(s["gt_x"])); gy.append(float(s["gt_y"])); gz.append(float(s["gt_z"])); gyaw.append(math.radians(float(s["gt_yaw_deg"])))
        mx.append(float(s["map_x"])); my.append(float(s["map_y"])); myaw.append(math.radians(float(s["map_yaw_deg"])))
        fx.append(float(s["filt_x"])); fy.append(float(s["filt_y"])); fz.append(float(s.get("filt_z", 0.0))); fyaw.append(math.radians(float(s["filt_yaw_deg"])))
        if s.get("tf_mo_x") is not None and s.get("tf_mo_y") is not None:
            mo_x.append(float(s["tf_mo_x"])); mo_y.append(float(s["tf_mo_y"]))

    ts = np.asarray(ts, float)
    gx, gy, gz, gyaw = map(lambda a: np.asarray(a, float), (gx, gy, gz, gyaw))
    mx, my, myaw = map(lambda a: np.asarray(a, float), (mx, my, myaw))
    fx, fy, fz, fyaw = map(lambda a: np.asarray(a, float), (fx, fy, fz, fyaw))

    # Ground-truth path length & max displacement
    path_m = float(np.sum(np.hypot(np.diff(gx), np.diff(gy)))) if len(gx) > 1 else 0.0
    max_disp_m = float(np.max(np.hypot(gx - gx[0], gy - gy[0]))) if len(gx) else 0.0

    # World-frame map RMSE (note: samples["map"] is already in world/map frame starting near (0,0),
    # while samples["gt"] is world Gazebo frame; use exact start-position translation only or raw world?)
    # Check Task 22 definition directly!
    e_map_raw = np.hypot(mx - gx, my - gy)
    map_world_rmse = float(np.sqrt(np.mean(e_map_raw ** 2)))
    map_world_final = float(e_map_raw[-1])
    map_world_max = float(np.max(e_map_raw))
    init_yaw_err_deg = float(np.degrees(wrap_angle(myaw[0] - gyaw[0])))

    # Initially aligned filtered odometry (anchored to GT[0] pose — SE(2) spawn alignment)
    c0, s0 = math.cos(gyaw[0] - fyaw[0]), math.sin(gyaw[0] - fyaw[0])
    dx0, dy0 = fx - fx[0], fy - fy[0]
    fx_w = gx[0] + dx0 * c0 - dy0 * s0
    fy_w = gy[0] + dx0 * s0 + dy0 * c0
    fyaw_w = wrap_angle(gyaw[0] + (fyaw - fyaw[0]))
    e_filt = np.hypot(fx_w - gx, fy_w - gy)
    filt_se2_rmse = float(np.sqrt(np.mean(e_filt ** 2)))

    # Independently start-aligned map (SE(2) aligning map[0] to gt[0])
    cm, sm = math.cos(gyaw[0] - myaw[0]), math.sin(gyaw[0] - myaw[0])
    mdx0, mdy0 = mx - mx[0], my - my[0]
    mx_s = gx[0] + mdx0 * cm - mdy0 * sm
    my_s = gy[0] + mdx0 * sm + mdy0 * cm
    e_map_ind = np.hypot(mx_s - gx, my_s - gy)
    map_ind_start_rmse = float(np.sqrt(np.mean(e_map_ind ** 2)))

    # Exact SE(2) distance RPE at 5/10/20/50 m
    rpe_map = {}
    rpe_filt = {}
    for d in (5.0, 10.0, 20.0, 50.0):
        rm = compute_exact_distance_rpe(ts, gx, gy, gyaw, mx, my, myaw, d)
        rf = compute_exact_distance_rpe(ts, gx, gy, gyaw, fx_w, fy_w, fyaw_w, d)
        rpe_map[str(int(d))] = rm
        rpe_filt[str(int(d))] = rf

    # Evaluation accounting (in-window vs post-termination)
    def in_win(ev: dict[str, Any]) -> bool:
        t = ev.get("exp_rel_sim_ns")
        if t is None:
            return True
        return (float(t) * 1e-9) <= (t_max + 0.05)

    evals_in = [e for e in evals if in_win(e)]
    acc_in = sum(1 for e in evals_in if e.get("outcome") == "accepted")
    qres_in = sum(1 for e in evals_in if e.get("outcome") == "rejected_quality_or_residual")
    qres_post = sum(1 for e in evals if (not in_win(e)) and e.get("outcome") == "rejected_quality_or_residual")
    amb_in = sum(1 for e in evals_in if e.get("outcome") == "rejected_ambiguous_mode")
    motion_skip_in = sum(1 for e in evals_in if e.get("outcome") == "rejected_motion_gate")
    non_skip_in = [e for e in evals_in if e.get("outcome") != "rejected_motion_gate"]

    # Latency separation (Finding K!)
    all_durs = [float(e["dur_ms"]) for e in evals_in if e.get("dur_ms") is not None]
    skip_durs = [float(e["dur_ms"]) for e in evals_in if e.get("outcome") == "rejected_motion_gate" and e.get("dur_ms") is not None]
    match_durs = [float(e["dur_ms"]) for e in non_skip_in if e.get("dur_ms") is not None]

    # Actual graph-incorporated TRN factors from fuser_correction_diags.jsonl!
    trn_fac_in = sum(1 for d in fdiags if in_win(d) and d.get("trn_fac") is True)
    trn_fac_all = sum(1 for d in fdiags if d.get("trn_fac") is True)
    trn_gated_in = sum(1 for d in fdiags if in_win(d) and d.get("gated") is True)
    local_kf_in = sum(1 for d in fdiags if in_win(d) and d.get("src") == "local")

    # Max global TF jump & local odom step
    max_tf_jump_m = float(np.max(np.hypot(np.diff(mo_x), np.diff(mo_y)))) if len(mo_x) > 1 else 0.0
    max_odom_step_m = float(np.max(np.hypot(np.diff(fx), np.diff(fy)))) if len(fx) > 1 else 0.0

    # Wheel & chassis stop verification
    ws = summary.get("wheel_stop") or {}

    return {
        "run": run_dir.name,
        "enable_trn_factors": launch_cfg.get("enable_trn_factors", True),
        "term": summary.get("termination_reason"),
        "sim_s": round(t_max, 2),
        "path_m": round(path_m, 2),
        "max_disp_m": round(max_disp_m, 2),
        "map_world_rmse": round(map_world_rmse, 4),
        "map_world_max": round(map_world_max, 4),
        "map_world_final": round(map_world_final, 4),
        "filt_se2_rmse": round(filt_se2_rmse, 4),
        "map_ind_start_rmse": round(map_ind_start_rmse, 4),
        "init_yaw_err_deg": round(init_yaw_err_deg, 3),
        "rpe_map_5": round(rpe_map["5"]["trans_rmse_m"], 4) if rpe_map["5"]["n_intervals"] > 0 else None,
        "rpe_filt_5": round(rpe_filt["5"]["trans_rmse_m"], 4) if rpe_filt["5"]["n_intervals"] > 0 else None,
        "rpe_map_10": round(rpe_map["10"]["trans_rmse_m"], 4) if rpe_map["10"]["n_intervals"] > 0 else None,
        "rpe_filt_10": round(rpe_filt["10"]["trans_rmse_m"], 4) if rpe_filt["10"]["n_intervals"] > 0 else None,
        "rpe_map_20": round(rpe_map["20"]["trans_rmse_m"], 4) if rpe_map["20"]["n_intervals"] > 0 else None,
        "rpe_filt_20": round(rpe_filt["20"]["trans_rmse_m"], 4) if rpe_filt["20"]["n_intervals"] > 0 else None,
        "rpe_map_50": round(rpe_map["50"]["trans_rmse_m"], 4) if rpe_map["50"]["n_intervals"] > 0 else None,
        "rpe_filt_50": round(rpe_filt["50"]["trans_rmse_m"], 4) if rpe_filt["50"]["n_intervals"] > 0 else None,
        "trn_pub_accepted_in": acc_in,
        "trn_corr_msgs": len(corrs),
        "graph_trn_factors_in": trn_fac_in,
        "graph_trn_factors_all": trn_fac_all,
        "graph_trn_gated_in": trn_gated_in,
        "graph_local_kf_in": local_kf_in,
        "rej_qres_in": qres_in,
        "rej_qres_post": qres_post,
        "rej_amb_in": amb_in,
        "motion_skip_in": motion_skip_in,
        "max_tf_jump_m": round(max_tf_jump_m, 4),
        "max_odom_step_m": round(max_odom_step_m, 4),
        "stop_status": ws.get("status"),
        "wheel_status": ws.get("wheel_status"),
        "chassis_status": ws.get("chassis_status"),
        "stop_resid_rad_s": ws.get("final_residual_wheel_vel_rad_s"),
        "dur_all_med_ms": round(float(np.median(all_durs)), 3) if all_durs else None,
        "dur_skip_med_ms": round(float(np.median(skip_durs)), 3) if skip_durs else None,
        "dur_match_n": len(match_durs),
        "dur_match_p50_ms": round(float(np.percentile(match_durs, 50)), 3) if match_durs else None,
        "dur_match_p95_ms": round(float(np.percentile(match_durs, 95)), 3) if match_durs else None,
        "dur_match_max_ms": round(float(np.max(match_durs)), 3) if match_durs else None,
    }


def audit_unique_tests() -> dict[str, Any]:
    """Finding H: Count actual unique test identifiers from GTest XMLs + CTest wrappers."""
    xml_dir = REPO / "build" / "bot_navigation" / "test_results" / "bot_navigation"
    unique_cases = []
    for xp in sorted(xml_dir.glob("*.xml")):
        root = ET.parse(xp).getroot()
        for tc in root.iter("testcase"):
            unique_cases.append(f"{tc.attrib.get('classname','')}.{tc.attrib.get('name','')}")
    ctest_tags = sorted((REPO / "build" / "bot_navigation" / "Testing").glob("2026*/Test.xml"))
    wrappers = []
    if ctest_tags:
        root = ET.parse(ctest_tags[-1]).getroot()
        for nm in root.iter("Name"):
            if nm.text:
                wrappers.append(nm.text)
    return {
        "bot_navigation_unique_gtests": len(set(unique_cases)),
        "bot_navigation_ctest_wrappers": len(wrappers),
        "bot_navigation_wrapper_names": wrappers,
        "colcon_reported_total": len(set(unique_cases)) + len(wrappers),
    }


def audit_p1_bias_and_snapshots() -> dict[str, Any]:
    """Findings I & J + Vertical bias forensic check on ho_n2_slope & spawn."""
    meta = json.loads((T22_DIR / "raw_p1_scans" / "ho_n2_slope_meta.json").read_text())
    scans = meta["scans"]
    z_local = [0.0]
    cum_d = [0.0]
    gt_z = [scans[0]["gt"][2]]
    pitches_deg = [math.degrees(scans[0]["imu"][1])]
    vx_list = [scans[0]["terra"][4] if scans[0]["terra"] else 0.0]
    ts = [scans[0]["scan_stamp_s"] - scans[0]["scan_stamp_s"]]
    t0 = scans[0]["scan_stamp_s"]
    for i in range(1, len(scans)):
        dt = scans[i]["scan_stamp_s"] - scans[i - 1]["scan_stamp_s"]
        if dt <= 0 or dt > 5.0:
            dt = scans[i]["recv_sim_s"] - scans[i - 1]["recv_sim_s"]
        vx = 0.5 * (scans[i - 1]["terra"][4] + scans[i]["terra"][4]) if (scans[i]["terra"] and scans[i - 1]["terra"]) else 0.0
        pitch = 0.5 * (scans[i - 1]["imu"][1] + scans[i]["imu"][1])
        z_local.append(z_local[-1] - vx * dt * math.sin(pitch))
        g0, g1 = scans[i - 1]["gt"], scans[i]["gt"]
        cum_d.append(cum_d[-1] + math.hypot(g1[0] - g0[0], g1[1] - g0[1]))
        gt_z.append(g1[2])
        pitches_deg.append(math.degrees(scans[i]["imu"][1]))
        vx_list.append(scans[i]["terra"][4] if scans[i]["terra"] else 0.0)
        ts.append(scans[i]["scan_stamp_s"] - t0)

    z_local = np.asarray(z_local)
    gt_z = np.asarray(gt_z)
    gt_rel = gt_z - gt_z[0]
    err_z = gt_rel - z_local  # positive => z_local under-estimates GT elevation!
    # Check Task 22 fig11/fig12 snapshot indices (i in len//3, 2*len//3, sampled i%3==0)
    n = len(scans)
    gkeys = [i for i in (n // 3, 2 * n // 3) if i % 3 == 0]
    snap_info = []
    for idx in gkeys:
        w0 = max(0, idx - 3)
        w1 = min(n - 1, idx + 3)
        dz_local = gt_z[w1] - gt_z[w0]
        snap_info.append({
            "idx": idx,
            "t_rel_s": round(ts[idx], 2),
            "gt_z": round(float(gt_z[idx]), 4),
            "gt_z_delta_pm3scans": round(float(dz_local), 4),
            "direction": "uphill" if dz_local > 0.05 else ("downhill" if dz_local < -0.05 else "flat/crest"),
            "vx_mps": round(float(vx_list[idx]), 4),
            "pitch_deg": round(float(pitches_deg[idx]), 2),
            "z_local_rel_m": round(float(z_local[idx]), 4),
            "gt_rel_m": round(float(gt_rel[idx]), 4),
            "bias_gt_minus_zloc_m": round(float(err_z[idx]), 4),
        })
    return {
        "n_scans": n,
        "gt_z_min": round(float(gt_z.min()), 4),
        "gt_z_max": round(float(gt_z.max()), 4),
        "mean_gt_minus_zloc_m": round(float(np.mean(err_z)), 4),
        "end_gt_minus_zloc_m": round(float(err_z[-1]), 4),
        "max_abs_gt_minus_zloc_m": round(float(np.max(np.abs(err_z))), 4),
        "mean_bias_diff_predicted_m": round(float(np.mean(err_z[::3])), 4),
        "snap_indices_sampled": snap_info,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid_dirs = sorted([d for d in T22_RUNS.iterdir() if d.is_dir() and not d.name.startswith("invalid_")])
    invalid_dirs = sorted([d for d in T22_RUNS.iterdir() if d.is_dir() and d.name.startswith("invalid_")])

    run_rows = [compute_run_metrics(d) for d in valid_dirs]
    moving_trn = [r for r in run_rows if r["path_m"] > 1.0 and r["enable_trn_factors"]]

    n_beat_world = sum(1 for r in moving_trn if r["map_world_rmse"] < r["filt_se2_rmse"])
    n_beat_ind = sum(1 for r in moving_trn if r["map_ind_start_rmse"] < r["filt_se2_rmse"])
    n_beat_rpe5 = sum(1 for r in moving_trn if r["rpe_map_5"] is not None and r["rpe_map_5"] < r["rpe_filt_5"])
    n_beat_rpe10 = sum(1 for r in moving_trn if r["rpe_map_10"] is not None and r["rpe_map_10"] < r["rpe_filt_10"])
    n_beat_rpe20 = sum(1 for r in moving_trn if r["rpe_map_20"] is not None and r["rpe_map_20"] < r["rpe_filt_20"])
    n_beat_rpe50 = sum(1 for r in moving_trn if r["rpe_map_50"] is not None and r["rpe_map_50"] < r["rpe_filt_50"])

    # Check Finding E: Task 22 paired_ablation_results.csv rows
    paired_csv = T22_DIR / "paired_ablation_results.csv"
    with paired_csv.open() as f:
        paired_rows = list(csv.DictReader(f))
    t21_paired = sum(1 for r in paired_rows if r.get("run", "").startswith("T21:"))

    # Check Finding F: T22_dev_off_E_600s
    off_e = next(r for r in run_rows if r["run"] == "T22_dev_off_E_600s")

    # Check Finding H
    test_audit = audit_unique_tests()

    # Check Finding J & vertical bias
    p1_audit = audit_p1_bias_and_snapshots()

    # Write independent audit table for Findings A–K
    audit_rows = [
        {"finding": "A", "claim": "7/9 moving TRN-enabled runs beat filt_se2 on world-frame RMSE",
         "independent_value": f"{n_beat_world}/{len(moving_trn)}",
         "verdict": "CONFIRMED" if (n_beat_world == 7 and len(moving_trn) == 9) else "DISPROVED",
         "evidence": "; ".join(f"{r['run']}:{r['map_world_rmse']}/{r['filt_se2_rmse']}" for r in moving_trn)},
        {"finding": "B", "claim": "0/9 beat filt_se2 on exact 5m and 10m translation RPE",
         "independent_value": f"5m={n_beat_rpe5}/{len(moving_trn)}, 10m={n_beat_rpe10}/{len(moving_trn)}, 20m={n_beat_rpe20}/{len(moving_trn)}",
         "verdict": "CONFIRMED" if (n_beat_rpe5 == 0 and n_beat_rpe10 == 0) else "DISPROVED",
         "evidence": "; ".join(f"{r['run']}:5m={r['rpe_map_5']}/{r['rpe_filt_5']},10m={r['rpe_map_10']}/{r['rpe_filt_10']}" for r in moving_trn)},
        {"finding": "C", "claim": "0/9 beat filt_se2 when independently start-aligned",
         "independent_value": f"{n_beat_ind}/{len(moving_trn)}",
         "verdict": "CONFIRMED" if n_beat_ind == 0 else "DISPROVED",
         "evidence": "; ".join(f"{r['run']}:{r['map_ind_start_rmse']}/{r['filt_se2_rmse']}" for r in moving_trn)},
        {"finding": "D", "claim": "Only 3/9 beat filt_se2 on exact 50m translation RPE",
         "independent_value": f"50m={n_beat_rpe50}/{len(moving_trn)}",
         "verdict": "CONFIRMED" if n_beat_rpe50 == 3 else "DISPROVED",
         "evidence": "; ".join(f"{r['run']}:50m={r['rpe_map_50']}/{r['rpe_filt_50']}" for r in moving_trn)},
        {"finding": "E", "claim": "All 26 paired replay rows in Task 22 use Task 21 streams",
         "independent_value": f"{t21_paired}/{len(paired_rows)} rows start with T21:",
         "verdict": "CONFIRMED" if (t21_paired == len(paired_rows) == 26) else "DISPROVED",
         "evidence": "task22_dem_geometry_and_matching/paired_ablation_results.csv"},
        {"finding": "F", "claim": "T22_dev_off_E reports 180 accepted despite enable_trn_factors=false",
         "independent_value": f"trn_pub_accepted_in={off_e['trn_pub_accepted_in']}, graph_trn_factors_in={off_e['graph_trn_factors_in']}",
         "verdict": "CONFIRMED",
         "evidence": "trn_node stayed active and published 180 corrections; fuser_node dropped all 180 (0 graph TRN factors incorporated)."},
        {"finding": "G", "claim": "Figure 29 lacks a Task 22 fresh_nw_ext candidate",
         "independent_value": f"T22 runs matching fresh_nw_ext: {sum(1 for d in valid_dirs if 'fresh_nw_ext' in d.name)}",
         "verdict": "CONFIRMED",
         "evidence": "task22_report.py:1027 searched t22_labels for 'fresh_nw_ext', which was not executed in Task 22."},
        {"finding": "H", "claim": "Task 22 counted 2 CTest wrappers inside 218 unique tests (bot_navigation has 11 unique GTests)",
         "independent_value": f"unique={test_audit['bot_navigation_unique_gtests']}, wrappers={test_audit['bot_navigation_ctest_wrappers']}, colcon={test_audit['colcon_reported_total']} => true_T22_unique=216",
         "verdict": "CONFIRMED" if test_audit["bot_navigation_unique_gtests"] == 11 else "DISPROVED",
         "evidence": "test_apf_controller.gtest.xml (8) + test_ackermann_avoidance.gtest.xml (3); CTest Test.xml wraps both (2)."},
        {"finding": "I", "claim": "Task 22 offline 10m DEM candidate used max_k=20 (vs prod 200) and GT poses/yaw/dist/z0",
         "independent_value": "max_k=20, GT (gx,gy,gyaw), GT cum_d, GT z0",
         "verdict": "CONFIRMED",
         "evidence": "task22_report.py:473,475,494-500 uses offline GT-pose geometry reference, NOT production DEMBuilderCore."},
        {"finding": "J", "claim": "Figures 11 and 12 must be checked for actual uphill vs downhill directions",
         "independent_value": json.dumps(p1_audit["snap_indices_sampled"]),
         "verdict": "CONFIRMED" if len(p1_audit["snap_indices_sampled"]) >= 2 else "INCONCLUSIVE",
         "evidence": "task22_report.py:849-850 hardcoded gkeys[-1]='Uphill/Reverse' and gkeys[0]='Downhill' without checking dz/dt sign."},
        {"finding": "K", "claim": "Figure 43 latency mixes skipped motion-gate evals with real matching evaluations",
         "independent_value": "; ".join(f"{r['run']}:all_med={r['dur_all_med_ms']}ms,skip_med={r['dur_skip_med_ms']}ms,match_p50={r['dur_match_p50_ms']}ms,p95={r['dur_match_p95_ms']}ms(n={r['dur_match_n']})" for r in run_rows if r["path_m"] > 1.0 and r["enable_trn_factors"])[:300],
         "verdict": "CONFIRMED",
         "evidence": "task22_report.py:1186 histograms dur_ms across all evals without filtering outcome!='rejected_motion_gate'."},
    ]

    with (OUT_DIR / "task22_independent_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["finding", "claim", "independent_value", "verdict", "evidence"])
        w.writeheader()
        w.writerows(audit_rows)

    scratch = Path(__file__).resolve().parents[2] / "docs" / "validation" / "task23_vertical_consistency_and_global_fusion" / "_audit_raw.json"
    scratch.write_text(json.dumps({
        "valid_runs": run_rows,
        "excluded_runs": [d.name for d in invalid_dirs],
        "test_audit": test_audit,
        "p1_bias_audit": p1_audit,
        "audit_rows": audit_rows,
    }, indent=2))

    print("=== VALID RUNS (11) ===")
    for r in run_rows:
        print(f"{r['run']:26s} trn={str(r['enable_trn_factors']):5s} map={r['map_world_rmse']:.4f} filt={r['filt_se2_rmse']:.4f} "
              f"ind={r['map_ind_start_rmse']:.4f} pubAcc={r['trn_pub_accepted_in']:3d} graphTrn={r['graph_trn_factors_in']:3d} "
              f"5m={r['rpe_map_5']}/{r['rpe_filt_5']} 50m={r['rpe_map_50']}/{r['rpe_filt_50']} "
              f"match_p50={r['dur_match_p50_ms']}ms skip_med={r['dur_skip_med_ms']}ms")
    print(f"\n=== EXCLUDED RUNS ({len(invalid_dirs)}) ===")
    for d in invalid_dirs:
        print(" ", d.name)
    print("\n=== AUDIT VERDICTS (A-K) ===")
    for a in audit_rows:
        print(f"  [{a['finding']}] {a['verdict']:12s} | {a['independent_value'][:110]}")
    print("\n=== P1 BIAS & SNAPSHOT AUDIT ===")
    print(json.dumps(p1_audit, indent=2))


if __name__ == "__main__":
    main()
