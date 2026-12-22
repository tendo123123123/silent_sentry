#!/usr/bin/env python3
"""Task 23 P1: True Task 22 paired replay (fuser_replay_cli) + partial-dimension & counterfactuals.

Runs all 9 moving Task 22 recorded streams through the actual compiled C++ `fuser_replay_cli`:
  A_no_trn_pub, B_trn_off_native, C_trn_off_common_kf,
  D_t22_xyz_yaw, E_xy_only, F_xy_yaw_noz (Task 23 candidate!)
Verifies 3x bit-for-bit determinism on ext_nw.
Runs individual-event counterfactual replay (--skip-trn-idx) on representative events.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))
from eval_se2 import compute_exact_distance_rpe  # noqa: E402

T22_RUNS = REPO / "docs" / "validation" / "task22_dem_geometry_and_matching" / "runs"
OUT = REPO / "docs" / "validation" / "task23_vertical_consistency_and_global_fusion"
SCRATCH = OUT / "_replays"
CLI = REPO / "install" / "ugv_estimation" / "lib" / "ugv_estimation" / "fuser_replay_cli"

MOVING_RUNS = [
    "T22_dev_E_mixed_600s",
    "T22_dev_ho_ne_420s",
    "T22_dev_ho_n2_360s",
    "T22_dev_fresh_sw_420s",
    "T22_dev_ext_nw_480s",
    "T22_rep_ext_nw_480s",
    "T22_unseen_n_arc_420s",
    "T22_unseen_ne_long_540s",
    "T22_unseen_nw_serp_480s",
]


def wrap_rad(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def load_gt(run_dir: Path):
    ts, gx, gy, gz, gyaw = [], [], [], [], []
    with (run_dir / "samples.jsonl").open() as f:
        for l in f:
            s = json.loads(l)
            if s.get("gt_x") is None or s.get("sim_ns") is None:
                continue
            ts.append(int(s["sim_ns"]))
            gx.append(float(s["gt_x"])); gy.append(float(s["gt_y"]))
            gz.append(float(s["gt_z"])); gyaw.append(math.radians(float(s["gt_yaw_deg"])))
    return np.array(ts, np.int64), np.array(gx), np.array(gy), np.array(gz), np.array(gyaw)


def load_traj(csv_path: Path):
    ts, mx, my, mz, myaw, ox, oy, oyaw = [], [], [], [], [], [], [], []
    with csv_path.open() as f:
        r = csv.DictReader(f)
        for row in r:
            ts.append(int(row["t_sim_ns"]))
            mx.append(float(row["map_x"])); my.append(float(row["map_y"])); mz.append(float(row["map_z"]))
            myaw.append(float(row["map_yaw"]))
            ox.append(float(row["odom_x"])); oy.append(float(row["odom_y"])); oyaw.append(float(row["odom_yaw"]))
    return (np.array(ts, np.int64), np.array(mx), np.array(my), np.array(mz),
            np.array(myaw), np.array(ox), np.array(oy), np.array(oyaw))


def eval_replay(gt_pack, traj_pack, summary):
    gts, gx, gy, gz, gyaw = gt_pack
    tts, mx, my, mz, myaw, ox, oy, oyaw = traj_pack
    # Interpolate GT onto replay common timeline inside [gts[0], gts[-1]]
    mask = (tts >= gts[0]) & (tts <= gts[-1])
    t = tts[mask] * 1e-9
    gt_t = gts * 1e-9
    gx_i = np.interp(t, gt_t, gx)
    gy_i = np.interp(t, gt_t, gy)
    gz_i = np.interp(t, gt_t, gz)
    gy_uw = np.unwrap(gyaw)
    gyaw_i = wrap_rad(np.interp(t, gt_t, gy_uw))
    mx, my, mz, myaw = mx[mask], my[mask], mz[mask], myaw[mask]
    # Note: replay starts at map=(0,0,0) with odom aligned at initial IMU pitch/roll; compute world RMSE & Z RMSE vs relative GT Z
    err_xy = np.hypot(mx - gx_i, my - gy_i)
    err_yaw_deg = np.degrees(np.abs(wrap_rad(myaw - gyaw_i)))
    err_z_rel = mz - (gz_i - gz_i[0])
    rpe5 = compute_exact_distance_rpe(t - t[0], gx_i, gy_i, gyaw_i, mx, my, myaw, 5.0)
    rpe10 = compute_exact_distance_rpe(t - t[0], gx_i, gy_i, gyaw_i, mx, my, myaw, 10.0)
    rpe20 = compute_exact_distance_rpe(t - t[0], gx_i, gy_i, gyaw_i, mx, my, myaw, 20.0)
    rpe50 = compute_exact_distance_rpe(t - t[0], gx_i, gy_i, gyaw_i, mx, my, myaw, 50.0)
    return {
        "world_rmse_m": round(float(np.sqrt(np.mean(err_xy ** 2))), 4),
        "world_max_m": round(float(np.max(err_xy)), 4),
        "world_final_m": round(float(err_xy[-1]), 4),
        "z_rel_rmse_m": round(float(np.sqrt(np.mean(err_z_rel ** 2))), 4),
        "z_rel_max_m": round(float(np.max(np.abs(err_z_rel))), 4),
        "yaw_rmse_deg": round(float(np.sqrt(np.mean(err_yaw_deg ** 2))), 4),
        "rpe5_t_m": round(rpe5["trans_rmse_m"], 4) if rpe5["n_intervals"] else None,
        "rpe10_t_m": round(rpe10["trans_rmse_m"], 4) if rpe10["n_intervals"] else None,
        "rpe20_t_m": round(rpe20["trans_rmse_m"], 4) if rpe20["n_intervals"] else None,
        "rpe50_t_m": round(rpe50["trans_rmse_m"], 4) if rpe50["n_intervals"] else None,
        "rpe10_r_deg": round(rpe10["rot_rmse_deg"], 4) if rpe10["n_intervals"] else None,
        "trn_kf": summary["trn_factors_inserted"],
        "local_kf": summary["local_keyframes"],
        "slip_kf": summary["slip_keyframes"],
        "gated": summary["mahal_gated"],
        "ooo_in": summary["out_of_order_input_count"],
        "wall_ms": summary["wall_ms"],
    }


def run_cli(stream: Path, out_dir: Path, extra_args: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(CLI), "--stream", str(stream), "--out-dir", str(out_dir)] + extra_args
    subprocess.run(cmd, check=True)
    return json.loads((out_dir / "replay_summary.json").read_text())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    paired_rows = []
    height_rows = []
    ckf_rows = []

    for rname in MOVING_RUNS:
        rd = T22_RUNS / rname
        stream = rd / "fuser_stream.jsonl"
        gt_pack = load_gt(rd)

        # First run D_t22_xyz_yaw so its events.jsonl anchors C_trn_off_common_kf
        d_dir = SCRATCH / f"{rname}_D_t22_xyz_yaw"
        d_sum = run_cli(stream, d_dir, ["--mode", "trn_on", "--use-trn-z", "1", "--use-trn-yaw", "1"])

        variants = [
            ("A_no_trn_pub",       ["--mode", "no_trn_pub"]),
            ("B_trn_off_native",   ["--mode", "trn_off"]),
            ("C_trn_off_common_kf",["--mode", "trn_off", "--common-kf-from", str(d_dir / "events.jsonl"), "--common-kf-skip-near-ms", "100"]),
            ("D_t22_xyz_yaw",      None),  # already ran
            ("E_xy_only",          ["--mode", "trn_on", "--use-trn-z", "0", "--use-trn-yaw", "0"]),
            ("F_xy_yaw_noz",       ["--mode", "trn_on", "--use-trn-z", "0", "--use-trn-yaw", "1"]),
        ]
        for vname, args in variants:
            vdir = SCRATCH / f"{rname}_{vname}"
            vsum = d_sum if args is None else run_cli(stream, vdir, args)
            ev = eval_replay(gt_pack, load_traj(vdir / "traj_common.csv"), vsum)
            row = {"run": rname, "variant": vname, **ev}
            paired_rows.append(row)
            if vname in ("D_t22_xyz_yaw", "E_xy_only", "F_xy_yaw_noz"):
                height_rows.append(row)
            if vname in ("B_trn_off_native", "C_trn_off_common_kf", "D_t22_xyz_yaw"):
                ckf_rows.append({
                    "run": rname, "variant": vname,
                    "local_kf": ev["local_kf"], "trn_kf": ev["trn_kf"],
                    "total_kf": ev["local_kf"] + ev["trn_kf"],
                    "world_rmse_m": ev["world_rmse_m"], "z_rel_rmse_m": ev["z_rel_rmse_m"],
                    "slip_kf": ev["slip_kf"], "ooo_in": ev["ooo_in"],
                })
        print(f"DONE {rname}: " + " | ".join(
            f"{r['variant'][:5]}={r['world_rmse_m']:.3f}(z={r['z_rel_rmse_m']:.2f})"
            for r in paired_rows if r["run"] == rname
        ))

    # 3x deterministic SHA-256 verification on T22_dev_ext_nw_480s F_xy_yaw_noz
    ext_stream = T22_RUNS / "T22_dev_ext_nw_480s" / "fuser_stream.jsonl"
    shas = []
    for rep in range(3):
        rep_dir = SCRATCH / f"det_check_ext_nw_rep{rep}"
        run_cli(ext_stream, rep_dir, ["--mode", "trn_on", "--use-trn-z", "0", "--use-trn-yaw", "1"])
        shas.append(hashlib.sha256((rep_dir / "traj_common.csv").read_bytes()).hexdigest())
    det_ok = len(set(shas)) == 1
    print(f"\n3x Determinism check (ext_nw F_xy_yaw_noz): identical={det_ok} sha={shas[0][:16]}")

    # Counterfactual single-event replay (--skip-trn-idx) on representative events
    cf_targets = [
        ("T22_dev_E_mixed_600s", [0, 30, 90, 150]),
        ("T22_dev_ho_ne_420s", [0, 20, 60, 120]),
        ("T22_dev_ho_n2_360s", [0, 15, 40, 75]),
        ("T22_dev_fresh_sw_420s", [0, 5, 10, 17]),
        ("T22_dev_ext_nw_480s", [0, 40, 100, 180]),
    ]
    cf_rows = []
    for rname, idxs in cf_targets:
        rd = T22_RUNS / rname
        stream = rd / "fuser_stream.jsonl"
        gt_pack = load_gt(rd)
        base_dir = SCRATCH / f"{rname}_F_xy_yaw_noz"
        base_traj = load_traj(base_dir / "traj_common.csv")
        base_sum = json.loads((base_dir / "replay_summary.json").read_text())
        base_ev = eval_replay(gt_pack, base_traj, base_sum)
        base_evs = [json.loads(l) for l in (base_dir / "events.jsonl").read_text().splitlines() if l.strip()]
        trn_evs = [e for e in base_evs if e.get("src") == "trn"]
        for k in idxs:
            if k >= len(trn_evs):
                continue
            cf_dir = SCRATCH / f"cf_{rname}_idx{k}"
            cf_sum = run_cli(stream, cf_dir, ["--mode", "trn_on", "--use-trn-z", "0", "--use-trn-yaw", "1", "--skip-trn-idx", str(k)])
            cf_traj = load_traj(cf_dir / "traj_common.csv")
            cf_ev = eval_replay(gt_pack, cf_traj, cf_sum)
            t_ev = int(trn_evs[k]["src_ns"])
            # Immediate effect at event time (+1 s) and downstream (+10 s)
            gts, gx, gy, _, _ = gt_pack
            mask_after = (base_traj[0] >= t_ev) & (base_traj[0] <= min(t_ev + 10_000_000_000, gts[-1]))
            t_a = base_traj[0][mask_after] * 1e-9
            gx_a = np.interp(t_a, gts * 1e-9, gx)
            gy_a = np.interp(t_a, gts * 1e-9, gy)
            e_with = np.hypot(base_traj[1][mask_after] - gx_a, base_traj[2][mask_after] - gy_a)
            e_without = np.hypot(cf_traj[1][mask_after] - gx_a, cf_traj[2][mask_after] - gy_a)
            d_imm = float(e_with[0] - e_without[0]) if len(e_with) else 0.0
            d_10s = float(np.mean(e_with - e_without)) if len(e_with) else 0.0
            cf_rows.append({
                "run": rname, "trn_idx": k, "t_rel_s": round((t_ev - int(gts[0])) * 1e-9, 2),
                "base_world_rmse_m": base_ev["world_rmse_m"], "cf_world_rmse_m": cf_ev["world_rmse_m"],
                "delta_global_rmse_m": round(base_ev["world_rmse_m"] - cf_ev["world_rmse_m"], 5),
                "delta_imm_err_m": round(d_imm, 4),
                "delta_10s_mean_err_m": round(d_10s, 4),
                "marginal_effect": "beneficial" if d_10s < -0.005 else ("harmful" if d_10s > 0.005 else "neutral"),
            })

    with (OUT / "paired_ablation_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader(); w.writerows(paired_rows)
    with (OUT / "height_factor_ablation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(height_rows[0].keys()))
        w.writeheader(); w.writerows(height_rows)
    with (OUT / "common_keyframe_validation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ckf_rows[0].keys()))
        w.writeheader(); w.writerows(ckf_rows)
    with (OUT / "correction_counterfactual_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cf_rows[0].keys()))
        w.writeheader(); w.writerows(cf_rows)
    (OUT / "_replay_determinism.json").write_text(json.dumps({"identical": det_ok, "shas": shas}, indent=2))
    print(f"Wrote {len(paired_rows)} paired rows, {len(cf_rows)} counterfactual rows.")


if __name__ == "__main__":
    main()
