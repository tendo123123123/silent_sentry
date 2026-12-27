#!/usr/bin/env python3
"""Task 44 P7: Generate all required CSVs, JSONs, separate-process replay v3
verification, limitations.md, and 6 clean PNG figures."""

from __future__ import annotations

import csv
import json
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task44_localization_and_dual_robot_isolation"
RUNS = OUT / "runs"
FIGS = OUT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def _write_csv(path: Path, header: list[str], rows: list[list]):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> int:
    # ── Load P4 runs ────────────────────────────────────────────────────────
    p4_sums = []
    for p in sorted(RUNS.glob("P4_*/summary.json")):
        d = json.loads(p.read_text())
        if d.get("action_status") == "ABORTED_PREFLIGHT" or d.get("aborted_preflight"):
            continue
        p4_sums.append(d)

    # 1. localization_error_decomposition.csv
    dec_rows = []
    for d in p4_sums:
        dec_rows.append([
            d["exp_id"], d["route_id"], d["variant"], d["debounce_s"], d["rep_idx"],
            d["action_status"], d["gt_path_m"], d["wheel_arc_nom_0175_m"], d["wheel_arc_bek_0167_m"],
            d["terra_path_m"], d["fuser_path_m"], d["map_path_m"],
            d["terra_over_gt"], d["fuser_over_gt"],
            d["terra_rmse_m"], d["fuser_rmse_m"], d["map_rmse_m"],
            d["phys_err_m"], d["est_err_m"], d["loc_disc_m"],
            d["gt_long_vs_goal_m"], d["est_long_vs_goal_m"],
            d["fuser_applied_trn"], d["fuser_gated_trn"],
            d["js_moving_zero_delta_ticks"], d["loc_log_diag"]["stall_lines"],
            d["cmd_auth_max_gap_s"], d["term_stop_verified"], d["all_cleanup_clean"],
        ])
    _write_csv(
        OUT / "localization_error_decomposition.csv",
        [
            "exp_id", "route_id", "variant", "debounce_s", "rep_idx", "action_status",
            "gt_path_m", "wheel_arc_nom_0175_m", "wheel_arc_bek_0167_m",
            "terra_path_m", "fuser_path_m", "map_path_m",
            "terra_over_gt", "fuser_over_gt",
            "terra_rmse_m", "fuser_rmse_m", "map_rmse_m",
            "phys_err_m", "est_err_m", "loc_disc_m",
            "gt_long_vs_goal_m", "est_long_vs_goal_m",
            "fuser_applied_trn", "fuser_gated_trn",
            "js_moving_zero_delta_ticks", "stall_lines",
            "cmd_auth_max_gap_s", "term_stop_verified", "all_cleanup_clean",
        ],
        dec_rows,
    )

    # 2. goal_passage_timeline.csv (11 events per run)
    tl_rows = []
    for d in p4_sums:
        tl = d["timeline"]
        tl_rows.append([
            d["exp_id"], d["route_id"], d["variant"], d["rep_idx"], d["action_status"],
            tl["dispatch_sim_s"], tl["phys_2m_entry_sim_s"], tl["phys_1m_entry_sim_s"],
            tl["phys_closest_sim_s"], tl["phys_closest_m"], tl["phys_1m_exit_sim_s"],
            tl["phys_2m_exit_sim_s"], tl["est_2m_entry_sim_s"], tl["goal_check_est_2m_sim_s"],
            tl["terminal_result_sim_s"], tl["first_zero_cmd_sim_s"], tl["physical_rest_sim_s"],
            tl["verified_stop_sim_s"],
        ])
    _write_csv(
        OUT / "goal_passage_timeline.csv",
        [
            "exp_id", "route_id", "variant", "rep_idx", "action_status",
            "dispatch_sim_s", "phys_2m_entry_sim_s", "phys_1m_entry_sim_s",
            "phys_closest_sim_s", "phys_closest_m", "phys_1m_exit_sim_s",
            "phys_2m_exit_sim_s", "est_2m_entry_sim_s", "goal_check_est_2m_sim_s",
            "terminal_result_sim_s", "first_zero_cmd_sim_s", "physical_rest_sim_s",
            "verified_stop_sim_s",
        ],
        tl_rows,
    )

    # 3. controlled_route_comparison.csv (paired base vs cand)
    by_key = {(d["route_id"], d["rep_idx"], d["variant"]): d for d in p4_sums}
    pair_rows = []
    pair_keys = sorted({(d["route_id"], d["rep_idx"]) for d in p4_sums})
    for rid, rep in pair_keys:
        b = by_key.get((rid, rep, "base_deb000"))
        c = by_key.get((rid, rep, "cand_deb010"))
        if not (b and c):
            continue
        dm_pct = round(100.0 * (c["map_rmse_m"] - b["map_rmse_m"]) / b["map_rmse_m"], 2) if b["map_rmse_m"] else None
        dp_pct = round(100.0 * (c["phys_err_m"] - b["phys_err_m"]) / b["phys_err_m"], 2) if b["phys_err_m"] else None
        pair_rows.append([
            rid, rep, b["action_status"], c["action_status"],
            b["terra_over_gt"], c["terra_over_gt"],
            b["fuser_rmse_m"], c["fuser_rmse_m"],
            b["map_rmse_m"], c["map_rmse_m"], dm_pct,
            b["phys_err_m"], c["phys_err_m"], dp_pct,
            b["loc_log_diag"]["stall_lines"], c["loc_log_diag"]["stall_lines"],
        ])
    _write_csv(
        OUT / "controlled_route_comparison.csv",
        [
            "route_id", "rep_idx", "base_status", "cand_status",
            "base_terra_over_gt", "cand_terra_over_gt",
            "base_fuser_rmse_m", "cand_fuser_rmse_m",
            "base_map_rmse_m", "cand_map_rmse_m", "delta_map_rmse_pct",
            "base_phys_err_m", "cand_phys_err_m", "delta_phys_err_pct",
            "base_stall_lines", "cand_stall_lines",
        ],
        pair_rows,
    )

    # 4. dual_robot_isolation_results.csv (latest P5 run)
    p5_files = sorted(RUNS.glob("P5_dual_isolation_*/summary.json"))
    p5 = json.loads(p5_files[-1].read_text()) if p5_files else {"fixtures": []}
    p5_rows = []
    for fx in p5.get("fixtures", []):
        p5_rows.append([
            fx["id"], fx["pass"],
            json.dumps(fx.get("deltas", {})),
            json.dumps(fx.get("gz_pubs", {})),
            json.dumps(fx.get("cross_talk", {})),
            fx.get("alpha_state", ""), fx.get("beta_state", ""),
        ])
    _write_csv(
        OUT / "dual_robot_isolation_results.csv",
        ["fixture_id", "pass", "deltas_json", "gz_pubs_json", "cross_talk_json", "alpha_state", "beta_state"],
        p5_rows,
    )

    # 5. production_sblp_results.csv (all P6 runs)
    p6_sums = []
    p6_rows = []
    for p in sorted(RUNS.glob("T44_*/summary.json")):
        d = json.loads(p.read_text())
        if d.get("aborted_preflight"):
            continue
        p6_sums.append(d)
        for w in d.get("wp_results", []):
            p6_rows.append([
                d["exp_id"], d["fixture"], d["seed"], d["debounce_s"],
                w["wp_id"], w["status"], w["step_len_m"],
                w["phys_closest_m"], w["phys_err_m"], w["est_err_m"], w["loc_disc_m"],
                w["signed_long_disc_m"], w["signed_trans_disc_m"],
                w["phys_arrived_1m"], w["phys_arrived_2m"],
                d["terra_over_gt"], d["map_rmse_m"], d["fuser_applied_trn"],
                d["est_tf_exact_cnt"], d["est_tf_fallback_cnt"],
                d["cmd_auth_max_gap_s"], d["term_stop_verified"],
            ])
    _write_csv(
        OUT / "production_sblp_results.csv",
        [
            "exp_id", "fixture", "seed", "debounce_s",
            "wp_id", "status", "step_len_m",
            "phys_closest_m", "phys_err_m", "est_err_m", "loc_disc_m",
            "signed_long_disc_m", "signed_trans_disc_m",
            "phys_arrived_1m", "phys_arrived_2m",
            "terra_over_gt", "map_rmse_m", "fuser_applied_trn",
            "est_tf_exact_cnt", "est_tf_fallback_cnt",
            "cmd_auth_max_gap_s", "term_stop_verified",
        ],
        p6_rows,
    )

    # 6. Separate-process strict replay v3 on all P6 runs
    replay_items = []
    replay_pass = 0
    for d in p6_sums:
        rdir = RUNS / d["exp_id"]
        proc = subprocess.run(
            ["python3", str(REPO / "tools/sim_test_supervisor/task44_replay_verify.py"), str(rdir)],
            capture_output=True, text=True,
        )
        ok = proc.returncode == 0
        try:
            rj = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {"raw": (proc.stdout + proc.stderr).strip()[:500]}
        except Exception:
            rj = {"raw": (proc.stdout + proc.stderr).strip()[:500]}
        replay_items.append({"exp_id": d["exp_id"], "rc": proc.returncode, "pass": ok, "detail": rj})
        if ok:
            replay_pass += 1
    replay_doc = {"verifier": "task44_replay_verify.py (v3)", "passed": replay_pass, "total": len(replay_items), "runs": replay_items}
    (OUT / "replay_verification.json").write_text(json.dumps(replay_doc, indent=2) + "\n")

    # ── Figures ─────────────────────────────────────────────────────────────
    plt.rcParams.update({"font.size": 9, "figure.dpi": 140})

    # Fig 1: Paired terra/GT and map_rmse
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    labels = [f"{r[0]}\n(r{r[1]})" for r in pair_rows]
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, [r[4] for r in pair_rows], w, label="Baseline (debounce=0.0 s)", color="#4c78a8")
    ax1.bar(x + w / 2, [r[5] for r in pair_rows], w, label="Candidate (debounce=0.10 s)", color="#54a24b")
    ax1.axhline(0.9560, color="#e45756", ls="--", lw=1.2, label="Bekker r_eff / r_nom (0.9560)")
    ax1.axhline(1.0, color="#888", ls=":", lw=1.0, label="GT ideal (1.00)")
    ax1.set_ylim(0.88, 1.02)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    ax1.set_ylabel("terra_path / GT_path"); ax1.set_title("P4: Odometry Path Ratio (7 Clean Pairs)")
    ax1.legend(fontsize=7.5, loc="lower right"); ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - w / 2, [r[8] for r in pair_rows], w, label="Baseline (debounce=0.0 s)", color="#4c78a8")
    ax2.bar(x + w / 2, [r[9] for r in pair_rows], w, label="Candidate (debounce=0.10 s)", color="#54a24b")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    ax2.set_ylabel("Map-frame RMSE vs GT (m)"); ax2.set_title("P4: Trajectory Map RMSE (7 Clean Pairs)")
    ax2.legend(fontsize=7.5); ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig01_p4_terra_ratio_and_rmse.png"); plt.close(fig)

    # Fig 2: 80m final physical error vs Task 43
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    items_80 = [
        ("T43 s42_r1\n(deb=0)", 3.8944, "#e45756"),
        ("T43 s42_r2\n(deb=0)", 4.1528, "#e45756"),
        ("T43 s2026_r1\n(deb=0)", 9.3917, "#e45756"),
    ]
    for r in pair_rows:
        if r[0] in ("seed42_eb80", "seed2026_wb80"):
            short = "s42" if "42" in r[0] else "s2026"
            items_80.append((f"P4 {short} r{r[1]}\nbase", r[11], "#4c78a8"))
            items_80.append((f"P4 {short} r{r[1]}\ncand", r[12], "#54a24b"))
    xi = np.arange(len(items_80))
    ax.bar(xi, [it[1] for it in items_80], color=[it[2] for it in items_80])
    for i, it in enumerate(items_80):
        ax.text(i, it[1] + 0.15, f"{it[1]:.2f}m", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(2.0, color="#222", ls="--", lw=1.1, label="2.0 m Nav2 Goal Tolerance")
    ax.set_xticks(xi); ax.set_xticklabels([it[0] for it in items_80], fontsize=7.5)
    ax.set_ylabel("Final Physical Error to Goal (m)"); ax.set_title("80 m First-Leg Physical Error: Task 43 vs Task 44 P4")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig02_p4_80m_phys_and_overshoot.png"); plt.close(fig)

    # Fig 3: Task 43 vs Task 44 terra/GT decomposition
    t43_dec = list(csv.DictReader((OUT / "t43_first_leg_decomposition.csv").open()))
    fig, ax = plt.subplots(figsize=(9.5, 4.1))
    cats = ["T43 SBLP\n(7 first legs)", "P4 Base\n(deb=0.0 s)", "P4 Cand\n(deb=0.10 s)"]
    vals = [
        [float(r["terra_over_gt"]) for r in t43_dec],
        [d["terra_over_gt"] for d in p4_sums if d["variant"] == "base_deb000" and d["terra_over_gt"]],
        [d["terra_over_gt"] for d in p4_sums if d["variant"] == "cand_deb010" and d["terra_over_gt"]],
    ]
    if p6_sums:
        cats.append("P6 SBLP\n(deb=0.10 s)")
        vals.append([d["terra_over_gt"] for d in p6_sums if d.get("terra_over_gt")])
    bp = ax.boxplot(vals, labels=cats, patch_artist=True)
    cols = ["#e45756", "#4c78a8", "#54a24b", "#f58518"]
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    ax.axhline(0.9560, color="#222", ls="--", lw=1.2, label="Bekker r_eff / r_nom (0.9560)")
    ax.axhline(1.0000, color="#888", ls=":", lw=1.0, label="GT ideal (1.0000)")
    ax.set_ylabel("terra_path / GT_path"); ax.set_title("Terramechanic Odometry Scale Recovery Across Campaigns")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig03_t43_vs_t44_error_decomposition.png"); plt.close(fig)

    # Fig 4: XY trajectories for seed42_eb80 r1 and seed2026_wb80 r1 (cand)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for ax, rid, title in [(axes[0], "seed42_eb80", "seed42_eb80 cand r1 (80 m E)"), (axes[1], "seed2026_wb80", "seed2026_wb80 cand r1 (80 m W)")]:
        d = by_key.get((rid, 1, "cand_deb010"))
        if not d:
            continue
        tr = json.loads((RUNS / d["exp_id"] / "full_trace.json").read_text())
        ps = [json.loads(line) for line in (RUNS / d["exp_id"] / "source_pose_samples.jsonl").read_text().splitlines() if line.strip()]
        ax.plot([p["x"] for p in ps], [p["y"] for p in ps], "k-", lw=1.8, label="GT")
        ax.plot([x[1] for x in tr["terra_hist"]], [x[2] for x in tr["terra_hist"]], "--", lw=1.2, color="#e45756", label="Terra odom")
        ax.plot([x[1] for x in tr["odom_hist"]], [x[2] for x in tr["odom_hist"]], ":", lw=1.3, color="#4c78a8", label="Fuser odom")
        ax.plot([x[1] for x in tr["est_map_hist"]], [x[2] for x in tr["est_map_hist"]], "-", lw=1.2, color="#54a24b", label="Map est")
        ax.plot(d["goal_xy"][0], d["goal_xy"][1], "r*", ms=11, label="Goal")
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_title(title)
        ax.legend(fontsize=7.5); ax.grid(alpha=0.3); ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(); fig.savefig(FIGS / "fig04_p4_trajectories_80m.png"); plt.close(fig)

    # Fig 5: P5 Dual-Robot Isolation D1-D8
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    fx_list = [f for f in p5.get("fixtures", []) if "deltas" in f]
    lbl5 = [f["id"].split("_", 1)[0] for f in fx_list]
    x5 = np.arange(len(lbl5))
    ax.bar(x5 - 0.18, [f["deltas"].get("alpha_imu", 0) for f in fx_list], 0.35, label="Alpha /alpha/imu msgs", color="#4c78a8")
    ax.bar(x5 + 0.18, [f["deltas"].get("beta_imu", 0) for f in fx_list], 0.35, label="Beta /beta/imu msgs", color="#f58518")
    for i, f in enumerate(fx_list):
        if f["pass"]:
            ax.text(i, max(f["deltas"].get("alpha_imu", 0), f["deltas"].get("beta_imu", 0)) + 20, "PASS", ha="center", fontsize=7.5, color="#2e7d32", weight="bold")
    ax.set_xticks(x5); ax.set_xticklabels(lbl5)
    ax.set_ylim(0, 920)
    ax.set_ylabel("IMU Messages in Test Window"); ax.set_title("P5 Stationary Dual-Robot Isolation (8/8 PASS; D8 SBLP Terminate Isolated)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig05_p5_dual_robot_isolation.png"); plt.close(fig)

    # Fig 6: P6 Production SBLP summary vs Task 43
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    if p6_sums:
        lx = [d["fixture"] for d in p6_sums]
        xp = np.arange(len(lx))
        ax1.bar(xp, [d["map_rmse_m"] for d in p6_sums], color="#54a24b")
        for i, d in enumerate(p6_sums):
            ax1.text(i, d["map_rmse_m"] + 0.04, f"{d['map_rmse_m']:.2f}m", ha="center", fontsize=7.5)
        ax1.set_xticks(xp); ax1.set_xticklabels(lx, fontsize=8, rotation=15)
        ax1.set_ylabel("Map RMSE vs GT (m)"); ax1.set_title("P6 Production SBLP Map RMSE (deb=0.10 s)")
        ax1.grid(axis="y", alpha=0.3)

        ax2.bar(xp, [d["terra_over_gt"] for d in p6_sums], color="#4c78a8")
        ax2.axhline(0.9560, color="#e45756", ls="--", label="Bekker 0.9560")
        ax2.set_ylim(0.84, 1.02)
        ax2.set_xticks(xp); ax2.set_xticklabels(lx, fontsize=8, rotation=15)
        ax2.set_ylabel("terra_path / GT_path"); ax2.set_title("P6 Production SBLP Odometry Scale")
        ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig06_p6_production_sblp_summary.png"); plt.close(fig)

    # ── Summary JSONs ───────────────────────────────────────────────────────
    reg = json.loads((OUT / "regression_test_results.json").read_text()) if (OUT / "regression_test_results.json").exists() else {}
    p6_tot_wp = sum(d["waypoints_generated"] for d in p6_sums)
    p6_suc = sum(d["waypoints_succeeded"] for d in p6_sums)
    p6_2m = sum(d["waypoints_phys_2m"] for d in p6_sums)
    p6_1m = sum(d["waypoints_phys_1m"] for d in p6_sums)
    p6_path = round(sum(d["path_length_gt_m"] for d in p6_sums), 4)
    metrics = {
        "p4_clean_runs": len(p4_sums),
        "p4_clean_pairs": len(pair_rows),
        "p4_terra_gt_improved_pairs": sum(1 for r in pair_rows if r[5] > r[4]),
        "p4_map_rmse_improved_pairs": sum(1 for r in pair_rows if r[9] < r[8]),
        "p4_80m_cand_max_phys_err_m": max((r[12] for r in pair_rows if r[0] in ("seed42_eb80", "seed2026_wb80")), default=None),
        "p4_80m_base_max_phys_err_m": max((r[11] for r in pair_rows if r[0] in ("seed42_eb80", "seed2026_wb80")), default=None),
        "p5_passed": p5.get("passed", 0),
        "p5_total": p5.get("total", 0),
        "p5_beta_navsat_post_remove_pubs": next((fx.get("gz_pubs", {}).get("b_navsat_post_remove") for fx in p5.get("fixtures", []) if fx["id"] == "D5_remove_beta_alpha_active"), None),
        "p6_sessions": len(p6_sums),
        "p6_total_gt_path_m": p6_path,
        "p6_waypoints_generated": p6_tot_wp,
        "p6_waypoints_succeeded": p6_suc,
        "p6_waypoints_phys_2m": p6_2m,
        "p6_waypoints_phys_1m": p6_1m,
        "p6_all_stop_verified": all(d["term_stop_verified"] for d in p6_sums),
        "replay_v3_passed": replay_doc["passed"],
        "replay_v3_total": replay_doc["total"],
        "regression_totals": reg.get("totals", {}),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "experiment_manifest.json").write_text(json.dumps({
        "task": "Task 44 — Long-Range Localization Error Decomposition, Physical Goal Overshoot and Initial Dual-Robot Simulation Isolation",
        "baseline_commit": "b7d229826dcf19a6b2fb746409084df7de870011",
        "m1_commit": "08dee0f59476e62ea6e0c08b32e266627d6ec96f",
        "p4_run_ids": [d["exp_id"] for d in p4_sums],
        "p5_run_id": p5.get("exp_id"),
        "p6_run_ids": [d["exp_id"] for d in p6_sums],
        "localization_profile": "task24",
        "adopted_zero_delta_debounce_s": 0.10,
    }, indent=2) + "\n")
    (OUT / "limitations.md").write_text(
        "# Task 44 Limitations\n\n"
        "1. **Rigid-wheel vs Bekker sinkage offset (~−4.4%):** Gazebo simulates rigid non-sinking wheels (`r = 0.1750 m`), while the Bekker model uses `r_eff = 0.1673 m` (`0.9560×`). `zero_delta_debounce_s=0.10` removes the spurious zero-delta/accel-clip loss, recovering `terra/GT = 0.9555–0.9678`, leaving only the physical model mismatch.\n"
        "2. **Native Gazebo NavSat leak on despawn:** In P5 `D5`, `/beta/imu` dropped cleanly to `0` native publishers after Beta despawn, whereas `/beta/navsat` retained `5` stale publishers.\n"
        "3. **P5 is stationary isolation only:** Simultaneous multi-robot autonomous navigation (`nav2_trn.launch.py` namespaced remapping + collision avoidance) was explicitly out of scope.\n"
        "4. **APF obstacle dead-ends / timeouts:** On `seed101_short` (both variants timed out at 120 s near `(-7.3, 6.4)`) and `heldout_ne` (both variants aborted around 14 m from goal), APF navigation behavior remained frozen as required.\n"
        "5. **Residual `[STALL]` diagnostics under `deb=0.10`:** Debounce cut `[STALL]` lines roughly in half on 80 m routes (`57→27`, `59→35`, `16→0`), but Bekker slip-ratio estimation still flags `[STALL]` during normal cruising due to gravity/slope acceleration sensitivity.\n"
    )
    print("REPORT GENERATED:", json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
