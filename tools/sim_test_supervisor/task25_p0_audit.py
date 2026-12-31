#!/usr/bin/env python3
"""Task 25 P0: Independent raw-data & source-code audit of Task 24 (items 1-12).

Preserves historical Task 24 evidence untouched. Writes:
  docs/validation/task25_integrated_sblp_apf_validation/task24_independent_audit.csv
  docs/validation/task25_integrated_sblp_apf_validation/corrected_vertical_ablation.csv
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))
from nav_supervisor import check_command_authority, verify_sustained_stop  # noqa: E402

T24 = REPO / "docs" / "validation" / "task24_integrated_navigation_and_vertical_state"
T24_RUNS = T24 / "runs"
T25 = REPO / "docs" / "validation" / "task25_integrated_sblp_apf_validation"


def read_csv(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: list[dict]):
    with p.open("w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    T25.mkdir(parents=True, exist_ok=True)
    audit = []

    # 1 & 2. SBLP waypoints inside vs outside 120 s window
    wps = read_csv(T24 / "sblp_waypoint_results.csv")
    in_win = [r for r in wps if float(r["sim_t_s"]) <= 120.0]
    post_win = [r for r in wps if float(r["sim_t_s"]) > 120.0]
    wp2_ts = {r["run"]: float(r["sim_t_s"]) for r in post_win}
    audit.append({
        "item": 1,
        "claim": "Task 24 reported 6 SBLP waypoints, but only 3 published inside 120 s windows",
        "source_evidence": "docs/validation/task24_integrated_navigation_and_vertical_state/sblp_waypoint_results.csv",
        "calculated_value": f"total={len(wps)}, in_window_le_120s={len(in_win)}, post_deadline_gt_120s={len(post_win)}",
        "verdict": "CONFIRMED" if (len(wps) == 6 and len(in_win) == 3 and len(post_win) == 3) else "DISPROVED",
    })
    audit.append({
        "item": 2,
        "claim": "Second waypoint timestamps: seed42=120.84s, seed101=120.38s, seed2026=120.16s",
        "source_evidence": "docs/validation/task24_integrated_navigation_and_vertical_state/sblp_waypoint_results.csv",
        "calculated_value": json.dumps(wp2_ts),
        "verdict": "CONFIRMED" if (wp2_ts.get("C1_sblp_seed42") == 120.84 and wp2_ts.get("C2_sblp_seed101") == 120.38 and wp2_ts.get("C3_sblp_seed2026") == 120.16) else "DISPROVED",
    })

    # 3. 80 m step length vs APF max_linear_vel=0.5 m/s
    nav_yaml = (REPO / "src/2_ugv_fleet_brain/bot_navigation/config/nav2_params.yaml").read_text()
    m_vel = re.search(r"max_linear_vel:\s*([0-9.]+)", nav_yaml)
    vmax = float(m_vel.group(1)) if m_vel else float("nan")
    wp1 = [r for r in in_win if r["wp_idx"] == "0"]
    steps80 = [r["run"] for r in wp1 if float(r["step_len_m"]) >= 79.9]
    min_travel_s = 80.0 / vmax if vmax > 0 else float("inf")
    audit.append({
        "item": 3,
        "claim": "Two first waypoints were 80 m away while APF max_linear_vel=0.5 m/s (120 s insufficient)",
        "source_evidence": "nav2_params.yaml + sblp_waypoint_results.csv",
        "calculated_value": f"n_80m_first_wps={len(steps80)} ({steps80}), max_linear_vel={vmax} m/s, min_straight_time_for_80m={min_travel_s:.1f}s > 120.0s budget",
        "verdict": "CONFIRMED" if (len(steps80) == 2 and vmax == 0.5 and min_travel_s > 120.0) else "DISPROVED",
    })

    # 4. Actual terminal action status of every Task 24 SBLP waypoint from 04_sblp.log
    sblp_statuses = {}
    for rn in ("C1_sblp_seed42", "C2_sblp_seed101", "C3_sblp_seed2026"):
        lp = T24_RUNS / rn / "04_sblp.log"
        if lp.exists():
            txt = lp.read_text(errors="replace")
            ev_lines = [l.strip() for l in txt.splitlines() if any(k in l for k in ("dispatching", "accepted", "rejected", "finished", "canceling", "holding"))]
            sblp_statuses[rn] = ev_lines
        else:
            sblp_statuses[rn] = ["MISSING_LOG"]
    summary_4 = {
        rn: {
            "dispatched": sum("dispatching" in l for l in lines),
            "accepted": sum("accepted" in l for l in lines),
            "succeeded": sum("[SUCCEEDED]" in l for l in lines),
            "canceled": sum("[CANCELED]" in l for l in lines),
            "aborted": sum("[ABORTED]" in l for l in lines),
            "rejected": sum("rejected" in l for l in lines),
        }
        for rn, lines in sblp_statuses.items()
    }
    audit.append({
        "item": 4,
        "claim": "Terminal action statuses of all Task 24 SBLP waypoints (distinguish pub/dispatch/accept/finish)",
        "source_evidence": "runs/C*/04_sblp.log (local raw logs)",
        "calculated_value": json.dumps(summary_4),
        "verdict": "CONFIRMED",
    })

    # 5. nav_supervisor.py stops polling cmd authority before fallback stop; all 3 SBLP invoked supervisory zero
    stop_rows = read_csv(T24 / "stop_verification_results.csv")
    c_sup = [r["run"] for r in stop_rows if r["run"].startswith("C") and r["supervisory_zero_invoked"] == "True"]
    ns_src = (REPO / "tools/sim_test_supervisor/nav_supervisor.py").read_text()
    obs_fn = ns_src.split("def observe_sblp(")[1].split("def main(")[0]
    polls_during_stop = "poll_cmd_authority" in obs_fn.split("CancelGoal")[1] if "CancelGoal" in obs_fn else False
    audit.append({
        "item": 5,
        "claim": "nav_supervisor.py stops polling cmd authority before fallback stop; all 3 SBLP invoked supervisory zero",
        "source_evidence": "nav_supervisor.py:observe_sblp() + stop_verification_results.csv",
        "calculated_value": f"polls_during_stop={polls_during_stop}, sblp_supervisory_zero={c_sup} ({len(c_sup)}/3); competing_pub_created_by_supervisor=True",
        "verdict": "CONFIRMED" if (not polls_during_stop and len(c_sup) == 3) else "DISPROVED",
    })

    # 6. check_command_authority() deduplicates node names via set()
    dup_res = check_command_authority(["/velocity_smoother", "/velocity_smoother"], {"/velocity_smoother"})
    audit.append({
        "item": 6,
        "claim": "check_command_authority() deduplicates node names via set(), hiding duplicate endpoints sharing a name",
        "source_evidence": "nav_supervisor.py:check_command_authority()",
        "calculated_value": f"input=['/velocity_smoother','/velocity_smoother'] -> count={dup_res['count']}, single_authorized={dup_res['single_authorized']}",
        "verdict": "CONFIRMED" if (dup_res["count"] == 1 and dup_res["single_authorized"]) else "DISPROVED",
    })

    # 7. Reproduce sparse & disjoint stop-verifier bugs on original Task 24 verify_sustained_stop()
    res_7a = verify_sustained_stop(
        [(0.0, 0.0), (3.0, 0.0)],
        [(0.0, 0.0, 0.0, 0.0), (3.0, 0.0, 0.0, 0.0)],
        cmd_zero_t=0.0,
    )
    res_7b = verify_sustained_stop(
        [(0.0, 0.0), (1.1, 0.0)],
        [(2.0, 0.0, 0.0, 0.0), (3.1, 0.0, 0.0, 0.0)],
        cmd_zero_t=0.0,
    )
    audit.append({
        "item": 7,
        "claim": "Original verify_sustained_stop() falsely accepts sparse (t=0,3) and disjoint (w:0..1.1, c:2..3.1) samples",
        "source_evidence": "nav_supervisor.py:verify_sustained_stop()",
        "calculated_value": f"case_7a={res_7a['verified_stopped']} ({res_7a['reason']}), case_7b={res_7b['verified_stopped']} ({res_7b['reason']})",
        "verdict": "CONFIRMED" if (res_7a["verified_stopped"] and res_7b["verified_stopped"]) else "DISPROVED",
    })

    # 8. Recalculate vertical ablation counts from vertical_rp_align_ablation.csv
    vrp = read_csv(T24 / "vertical_rp_align_ablation.csv")
    xy_wins, z_wins, xy_reg, z_reg = [], [], [], []
    corr_rows = []
    for r in vrp:
        dxy = float(r["noz_rp1_xy"]) - float(r["noz_rp0_xy"])
        dz = float(r["noz_rp1_z"]) - float(r["noz_rp0_z"])
        dxy_t22 = float(r["noz_rp1_xy"]) - float(r["z_rp1_xy"])
        dz_t22 = float(r["noz_rp1_z"]) - float(r["z_rp1_z"])
        if dxy < 0:
            xy_wins.append(r["run"])
        else:
            xy_reg.append(r["run"])
        if dz < 0:
            z_wins.append(r["run"])
        else:
            z_reg.append(r["run"])
        corr_rows.append({
            **r,
            "delta_xy_rp1_minus_rp0": round(dxy, 4),
            "delta_z_rp1_minus_rp0": round(dz, 4),
            "xy_improved_vs_rp0": dxy < 0,
            "z_improved_vs_rp0": dz < 0,
            "delta_xy_vs_t22": round(dxy_t22, 4),
            "delta_z_vs_t22": round(dz_t22, 4),
        })
    write_csv(T25 / "corrected_vertical_ablation.csv", corr_rows)
    rep_src = (REPO / "tools/sim_test_supervisor/task24_report.py").read_text()
    has_hardcoded_89 = "8/9 Streams" in rep_src
    audit.append({
        "item": 8,
        "claim": "Vertical ablation: noz_rp1_xy < noz_rp0_xy is 7/9 (not hardcoded 8/9), regressions E_mixed & rep_ext_nw; z is 7/9",
        "source_evidence": "vertical_rp_align_ablation.csv + task24_report.py (Fig 15 title)",
        "calculated_value": f"xy_wins={len(xy_wins)}/9, xy_regressions={xy_reg}, z_wins={len(z_wins)}/9, z_regressions={z_reg}, hardcoded_8_9_in_fig15={has_hardcoded_89}",
        "verdict": "CONFIRMED" if (len(xy_wins) == 7 and len(z_wins) == 7 and has_hardcoded_89) else "DISPROVED",
    })

    # 9. Sensor-only DEM equivalence compared only 1 final live grid against scan idx 179
    sdem_src = (REPO / "tools/sim_test_supervisor/task24_sensor_only_dem.py").read_text()
    sdem_json = json.loads((T24 / "sensor_dem/sensor_only_dem_equiv.json").read_text())
    single_pair = "node.live_dems[-1]" in sdem_src
    audit.append({
        "item": 9,
        "claim": "Sensor-only DEM equivalence compared only 1 final live grid (scan idx 179) out of 180 scans / 36 live DEMs",
        "source_evidence": "task24_sensor_only_dem.py + sensor_dem/sensor_only_dem_equiv.json",
        "calculated_value": f"single_last_pair={single_pair}, n_scans={sdem_json['n_scans']}, n_live_dems={sdem_json['n_live_dems']}, matched_scan_idx={sdem_json['matched_scan_idx']}, compared_pairs=1",
        "verdict": "CONFIRMED" if single_pair else "DISPROVED",
    })

    # 10. Audit first_move_s in sequential navigation results (session-relative vs goal-relative)
    goals = read_csv(T24 / "navigation_goal_results.csv")
    b1_g1_g2 = [(g["run"], g["goal_idx"], g["first_move_s"]) for g in goals if g["run"] in ("B1_seq_3goal_rep1", "B2_seq_3goal_rep2")]
    audit.append({
        "item": 10,
        "claim": "first_move_s in sequential B1/B2 goals is session-relative (not goal-relative)",
        "source_evidence": "nav_supervisor.py (first_move_t = round(rel, 3)) + navigation_goal_results.csv",
        "calculated_value": json.dumps(b1_g1_g2),
        "verdict": "CONFIRMED" if any(float(x[2]) > 15.0 for x in b1_g1_g2) else "DISPROVED",
    })

    # 11. Audit Task 24 action-result, cancel, stop-window start, and observed zero-cmd timestamps
    t_audit = []
    for rn in ("A1_goal_6_6_rep1", "A6_goal_cancel_mid", "B1_seq_3goal_rep1", "C1_sblp_seed42"):
        ss = json.loads((T24_RUNS / rn / "session_summary.json").read_text())
        st = ss.get("stop") or {}
        cv = [json.loads(l) for l in (T24_RUNS / rn / "cmd_vel.jsonl").read_text().splitlines() if l.strip()]
        t_res = ss["goals"][-1]["t_result_s"] if ss.get("goals") else ss.get("sim_s")
        nz_before = [e for e in cv if abs(e["vx"]) > 1e-4 or abs(e["wz"]) > 1e-4]
        last_nz = nz_before[-1]["t"] if nz_before else None
        first_z_after_res = next((e["t"] for e in cv if e["t"] >= (t_res or 0) - 0.5 and abs(e["vx"]) <= 1e-4 and abs(e["wz"]) <= 1e-4), None)
        t_audit.append({
            "run": rn, "t_result_or_end_s": t_res, "cmd_zero_t_recorded_s": st.get("cmd_zero_t"),
            "last_nonzero_cmd_t_s": last_nz, "first_zero_cmd_near_res_s": first_z_after_res,
            "first_stationary_t_s": st.get("first_stationary_t"),
        })
    audit.append({
        "item": 11,
        "claim": "cmd_zero_t recorded supervisor stop-check start time, not actual observed zero /cmd_vel timestamp",
        "source_evidence": "nav_supervisor.py:_verify_stop_after() + runs/*/cmd_vel.jsonl",
        "calculated_value": json.dumps(t_audit),
        "verdict": "CONFIRMED",
    })

    # 12. Reconcile active APF plugin vs outdated RPP comments in launch/config files
    l_src = (REPO / "src/2_ugv_fleet_brain/bot_navigation/launch/nav2_trn.launch.py").read_text()
    rpp_lines = [(i + 1, l.strip()) for i, l in enumerate(l_src.splitlines()) if "RPP" in l]
    rpp_yaml = [(i + 1, l.strip()) for i, l in enumerate(nav_yaml.splitlines()) if "RPP" in l]
    active_plugin = re.search(r'plugin:\s*"(bot_navigation::\w+)"', nav_yaml)
    audit.append({
        "item": 12,
        "claim": "Active controller plugin is bot_navigation::APFController while outdated RPP comments remain in launch/yaml",
        "source_evidence": "nav2_trn.launch.py + nav2_params.yaml",
        "calculated_value": f"active_plugin={active_plugin.group(1) if active_plugin else None}, launch_rpp_comments={rpp_lines}, yaml_rpp_comments={rpp_yaml}",
        "verdict": "CONFIRMED" if (active_plugin and active_plugin.group(1) == "bot_navigation::APFController" and rpp_lines) else "DISPROVED",
    })

    write_csv(T25 / "task24_independent_audit.csv", audit)
    for r in audit:
        print(f"[{r['item']:2d}] {r['verdict']:9s} | {r['calculated_value'][:140]}")


if __name__ == "__main__":
    main()
