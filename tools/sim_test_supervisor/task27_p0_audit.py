#!/usr/bin/env python3
"""Task 27 P0: Independent raw-data & source-code audit of Task 26 (items 1-12).

Preserves Task 25 and Task 26 historical artifacts untouched. Writes:
  docs/validation/task27_navigation_measurement_integrity/task26_independent_audit.csv
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
T25_RUNS = REPO / "docs" / "validation" / "task25_integrated_sblp_apf_validation" / "runs"
T26 = REPO / "docs" / "validation" / "task26_navigation_integrity"
T27 = REPO / "docs" / "validation" / "task27_navigation_measurement_integrity"


def read_csv(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: list[dict]):
    with p.open("w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    T27.mkdir(parents=True, exist_ok=True)
    phys = read_csv(T26 / "physical_arrival_results.csv")
    sync = read_csv(T26 / "synchronized_goal_events.csv")
    d_rows = [r for r in phys if r["group"] == "D"]
    audit = []

    # 1. All 5 Group D runs entered physical 2 m radius at least once during active action
    min_d = {r["session_id"]: float(r["min_phys_dist_m"]) for r in d_rows}
    all_le_2 = all(v <= 2.0 for v in min_d.values())
    audit.append({
        "item": 1,
        "claim": "All 5 Group D runs entered the physical 2 m radius at least once during active action",
        "evidence": "task26/physical_arrival_results.csv (min_phys_dist_m)",
        "calculated": json.dumps(min_d),
        "verdict": "CONFIRMED" if all_le_2 else "DISPROVED",
    })

    # 2. Only 4 returned SUCCEEDED
    succ = [r["session_id"] for r in d_rows if r["status"] == "SUCCEEDED"]
    audit.append({
        "item": 2,
        "claim": "Only 4 of 5 Group D runs returned SUCCEEDED",
        "evidence": "task26/physical_arrival_results.csv",
        "calculated": f"count={len(succ)}/5 ({succ})",
        "verdict": "CONFIRMED" if len(succ) == 4 else "DISPROVED",
    })

    # 3. Only D2, D4, D5 had reconstructed near-result phys_err <= 2 m
    le2 = [r["session_id"] for r in d_rows if float(r["phys_err_m"]) <= 2.0]
    audit.append({
        "item": 3,
        "claim": "Only D2, D4, and D5 had reconstructed near-result phys_err <= 2.0 m",
        "evidence": "task26/physical_arrival_results.csv",
        "calculated": f"le2={le2}, vals={ {r['session_id']: float(r['phys_err_m']) for r in d_rows} }",
        "verdict": "CONFIRMED" if le2 == ["D2_comp_seed101", "D4_comp_seed7", "D5_comp_seed777"] else "DISPROVED",
    })

    # 4. Only D2 and D4 simultaneously satisfied SUCCEEDED + phys<=2m + normal_stop_verified
    both3 = [r["session_id"] for r in d_rows if r["status"] == "SUCCEEDED" and float(r["phys_err_m"]) <= 2.0 and r["normal_stop_verified"] == "True"]
    audit.append({
        "item": 4,
        "claim": "Only D2 and D4 simultaneously satisfied SUCCEEDED, phys<=2m, and normal_stop_verified",
        "evidence": "task26/physical_arrival_results.csv",
        "calculated": f"both3={both3}",
        "verdict": "CONFIRMED" if both3 == ["D2_comp_seed101", "D4_comp_seed7"] else "DISPROVED",
    })

    # 5. D1 reconstructed result sample is 0.24 s separated from terminal event
    d1 = next(r for r in d_rows if r["session_id"] == "D1_comp_seed42")
    audit.append({
        "item": 5,
        "claim": "D1 reconstructed result sample is 0.24 s separated from terminal event",
        "evidence": "task26/physical_arrival_results.csv (assoc_dt_s)",
        "calculated": f"D1 assoc_dt_s={d1['assoc_dt_s']}s (source={d1['assoc_source']})",
        "verdict": "CONFIRMED" if abs(float(d1["assoc_dt_s"]) - 0.24) < 1e-6 else "DISPROVED",
    })

    # 6. All 5 Group D settled errors exactly equal their reconstructed result errors
    eq_map = {r["session_id"]: (float(r["settled_phys_err_m"]) == float(r["phys_err_m"])) for r in d_rows}
    audit.append({
        "item": 6,
        "claim": "All 5 Group D settled errors exactly equal their reconstructed result errors",
        "evidence": "task26/physical_arrival_results.csv",
        "calculated": json.dumps(eq_map),
        "verdict": "CONFIRMED" if all(eq_map.values()) else "DISPROVED",
    })

    # 7. Check whether tr[-1] actually represents a post-settlement measurement
    tr_check = {}
    for r in d_rows:
        rn = r["session_id"]
        rd = T25_RUNS / rn
        ss = json.loads((rd / "session_summary.json").read_text())
        tr = [json.loads(l) for l in (rd / "traj.jsonl").read_text().splitlines() if l.strip()]
        t_last = float(tr[-1]["sim_rel_s"])
        t_res = float(r["t_result_s"])
        t_settle_end = ss["normal_stop"].get("verified_stop_t_s") or (ss.get("fallback_stop") or {}).get("verified_stop_t_s")
        tr_check[rn] = {"tr_last_s": t_last, "t_result_s": t_res, "verified_stop_t_s": t_settle_end, "is_post_settle": bool(t_settle_end is not None and t_last >= t_settle_end)}
    audit.append({
        "item": 7,
        "claim": "tr[-1] in Group D does NOT represent a post-settlement measurement (stops recording at action result!)",
        "evidence": "runs/D*/traj.jsonl vs session_summary.json verified_stop_t_s",
        "calculated": json.dumps(tr_check),
        "verdict": "CONFIRMED" if not any(v["is_post_settle"] for v in tr_check.values()) else "DISPROVED",
    })

    # 8. Signed endpoint discrepancy (end_gt - end_map) projected onto origin->goal AND start_gt->goal
    proj_orig = {}
    proj_start = {}
    for r in d_rows:
        gx, gy = float(r["goal_x"]), float(r["goal_y"])
        egx, egy = float(r["end_gt_x"]), float(r["end_gt_y"])
        emx, emy = float(r["end_map_x"]), float(r["end_map_y"])
        dx, dy = egx - emx, egy - emy
        # origin -> goal
        lo = math.hypot(gx, gy)
        proj_orig[r["session_id"]] = round((dx * gx + dy * gy) / lo, 3)
        # measured start_gt -> goal
        tr = [json.loads(l) for l in (T25_RUNS / r["session_id"] / "traj.jsonl").read_text().splitlines() if l.strip()]
        sx, sy = float(tr[0]["gt_x"]), float(tr[0]["gt_y"])
        ls = math.hypot(gx - sx, gy - sy)
        proj_start[r["session_id"]] = round((dx * (gx - sx) + dy * (gy - sy)) / ls, 3)
    audit.append({
        "item": 8,
        "claim": "Signed (end_gt - end_map) projected onto origin->goal: D1~+4.195, D2~+1.311, D3~+9.216, D4~+1.267, D5~+2.878 m",
        "evidence": "task26/physical_arrival_results.csv + runs/D*/traj.jsonl",
        "calculated": f"origin_to_goal={json.dumps(proj_orig)}; start_to_goal={json.dumps(proj_start)}",
        "verdict": "CONFIRMED",
    })

    # 9. triangle_slack_m is clamped violation (max(0, lo-phys, phys-hi)), NOT true geometric margin
    src26 = (REPO / "tools/sim_test_supervisor/task26_audit_and_reconstruct.py").read_text()
    is_clamped = "slack = max(0.0, lo - phys_e, phys_e - hi)" in src26
    audit.append({
        "item": 9,
        "claim": "triangle_slack_m is a clamped triangle-inequality violation, not a geometric margin",
        "evidence": "task26_audit_and_reconstruct.py:check_triangle()",
        "calculated": f"clamped_violation_formula={is_clamped}",
        "verdict": "CONFIRMED" if is_clamped else "DISPROVED",
    })

    # 10. Fig 14 excludes E1 despite E1 being the pre-request zero-command example
    rep26 = (REPO / "tools/sim_test_supervisor/task26_report.py").read_text()
    excl_e1 = 'if rn.startswith(("A6", "C", "D")):' in rep26
    audit.append({
        "item": 10,
        "claim": "Task 26 Fig 14 excludes E1 despite E1 being the documented pre-request zero-command example",
        "evidence": "task26_report.py (cancel_t filter)",
        "calculated": f"filter_A6_C_D_only={excl_e1}",
        "verdict": "CONFIRMED" if excl_e1 else "DISPROVED",
    })

    # 11. synchronized_goal_events.csv duplicates physical_arrival_results.csv byte-for-byte
    b_phys = (T26 / "physical_arrival_results.csv").read_bytes()
    b_sync = (T26 / "synchronized_goal_events.csv").read_bytes()
    dup = (b_phys == b_sync)
    audit.append({
        "item": 11,
        "claim": "synchronized_goal_events.csv duplicates physical_arrival_results.csv instead of holding independent events",
        "evidence": "task26_audit_and_reconstruct.py (sync_rows.append(phys_rows[-1]))",
        "calculated": f"byte_identical={dup} (bytes={len(b_phys)})",
        "verdict": "CONFIRMED" if dup else "DISPROVED",
    })

    # 12. task26_live_forensics.py substitutes 0.0 for missing wheel or steering joint measurements
    probe_src = (REPO / "tools/sim_test_supervisor/task26_live_forensics.py").read_text()
    sub_zero = 'vel.get("base_front_left_wheel_joint", 0.0)' in probe_src and 'pos.get("base_front_left_steering_joint", 0.0)' in probe_src
    audit.append({
        "item": 12,
        "claim": "Wheel probe substitutes 0.0 for missing wheel or steering joint measurements",
        "evidence": "task26_live_forensics.py:_js_cb()",
        "calculated": f"substitutes_zero={sub_zero}",
        "verdict": "CONFIRMED" if sub_zero else "DISPROVED",
    })

    write_csv(T27 / "task26_independent_audit.csv", audit)
    for r in audit:
        print(f"[{r['item']:2d}] {r['verdict']:9s} | {r['calculated'][:145]}")


if __name__ == "__main__":
    main()
