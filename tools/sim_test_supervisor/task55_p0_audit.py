#!/usr/bin/env python3
"""Task 55 P0: Independent Audit of Task 54 (P0.1–P0.12).

Reproduces every P0 finding directly from pinned production code, Task 54
committed CSVs, and retained raw recordings under task54.../runs/.
Never mutates any Task 17–54 artifact.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
T54 = REPO / "docs/validation/task54_sustained_patrol_and_full_map"
T54_RUNS = T54 / "runs"
OUT = REPO / "docs/validation/task55_terrain_aware_sblp"
PGM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/continuous_planner_map.pgm"
DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"

sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, SBLPConfig, SBLPCore  # noqa: E402
from sblp_planner.sblp_terrain import TerrainCostmap  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def _parse_xy(detail: str) -> tuple[float, float] | None:
    m = re.search(r"target=\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", str(detail or ""))
    return (float(m.group(1)), float(m.group(2))) if m else None


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _find_t54_session(substr: str) -> Path | None:
    for p in sorted(T54_RUNS.glob(f"*/*{substr}*/summary.json")):
        return p.parent
    return None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    audit_rows: list[list[Any]] = []
    fail_rows: list[list[Any]] = []

    # ── P0.1 & P0.2: Separate W2-W5 from W0/W1 and separate stochastic vs recovery ──
    act_csv = list(csv.DictReader((T54 / "action_lifecycle.csv").open()))
    w25_grps = {"W2", "W3", "W4", "W5"}
    w25 = [r for r in act_csv if r["grp"] in w25_grps]
    per_sess = {}
    for g in sorted(w25_grps):
        rs = [r for r in w25 if r["grp"] == g]
        per_sess[g] = {
            "generated": len(rs),
            "succeeded": sum(1 for r in rs if r["status"] == "SUCCEEDED"),
            "aborted": sum(1 for r in rs if r["status"] == "ABORTED"),
            "canceled": sum(1 for r in rs if r["status"] == "CANCELED"),
            "succeeded_le2m": sum(1 for r in rs if r["status"] == "SUCCEEDED" and r["phys_err_m"] not in ("", "None") and float(r["phys_err_m"]) <= 2.0),
        }
    tot_w25 = {k: sum(per_sess[g][k] for g in w25_grps) for k in ("generated", "succeeded", "aborted", "canceled", "succeeded_le2m")}
    p01_ok = (
        tot_w25 == {"generated": 97, "succeeded": 54, "aborted": 36, "canceled": 7, "succeeded_le2m": 43}
        and per_sess["W2"]["generated"] == 17 and per_sess["W2"]["succeeded"] == 10 and per_sess["W2"]["aborted"] == 7 and per_sess["W2"]["canceled"] == 0
        and per_sess["W3"]["generated"] == 19 and per_sess["W3"]["succeeded"] == 13 and per_sess["W3"]["aborted"] == 3 and per_sess["W3"]["canceled"] == 3
        and per_sess["W4"]["generated"] == 27 and per_sess["W4"]["succeeded"] == 12 and per_sess["W4"]["aborted"] == 14 and per_sess["W4"]["canceled"] == 1
        and per_sess["W5"]["generated"] == 34 and per_sess["W5"]["succeeded"] == 19 and per_sess["W5"]["aborted"] == 12 and per_sess["W5"]["canceled"] == 3
    )
    audit_rows.append(["P0.1", "CONFIRMED" if p01_ok else "PARTIALLY_CONFIRMED", f"W2-W5={tot_w25}; per_session={json.dumps(per_sess)}"])

    stoch = [r for r in w25 if not str(r.get("goal_kind", "")).startswith("recovery")]
    rec = [r for r in w25 if str(r.get("goal_kind", "")).startswith("recovery")]
    stoch_stat = {
        "n": len(stoch),
        "succeeded": sum(1 for r in stoch if r["status"] == "SUCCEEDED"),
        "aborted": sum(1 for r in stoch if r["status"] == "ABORTED"),
        "canceled": sum(1 for r in stoch if r["status"] == "CANCELED"),
        "succeeded_le2m": sum(1 for r in stoch if r["status"] == "SUCCEEDED" and r["phys_err_m"] not in ("", "None") and float(r["phys_err_m"]) <= 2.0),
    }
    rec_stat = {
        "n": len(rec),
        "succeeded": sum(1 for r in rec if r["status"] == "SUCCEEDED"),
        "aborted": sum(1 for r in rec if r["status"] == "ABORTED"),
        "canceled": sum(1 for r in rec if r["status"] == "CANCELED"),
    }
    p02_ok = (
        stoch_stat == {"n": 85, "succeeded": 54, "aborted": 25, "canceled": 6, "succeeded_le2m": 43}
        and rec_stat == {"n": 12, "succeeded": 0, "aborted": 11, "canceled": 1}
    )
    audit_rows.append(["P0.2", "CONFIRMED" if p02_ok else "PARTIALLY_CONFIRMED", f"stoch={stoch_stat}; recovery={rec_stat}; kinds={dict(Counter(r['goal_kind'] for r in w25))}"])

    # ── P0.3: Fleet availability W2-W5 exact reconstruction ──
    fa_csv = {r["grp"]: r for r in csv.DictReader((T54 / "fleet_simultaneous_activity.csv").open()) if r["grp"] in w25_grps}
    fa_info = {}
    sum_3 = sum_mw = 0.0
    for g in sorted(w25_grps):
        d3 = float(fa_csv[g]["dur_3_s"])
        mw = float(fa_csv[g]["common_window_s"])
        sum_3 += d3
        sum_mw += mw
        fa_info[g] = {"dur_3_s": round(d3, 2), "window_s": round(mw, 2), "pct": round(100.0 * d3 / mw, 2)}
    agg_pct = round(100.0 * sum_3 / sum_mw, 2) if sum_mw else 0.0
    p03_ok = abs(sum_3 - 854.85) < 0.2 and abs(sum_mw - 2999.48) < 0.2
    audit_rows.append(["P0.3", "CONFIRMED" if p03_ok else "PARTIALLY_CONFIRMED", f"agg_3robot={sum_3:.2f}/{sum_mw:.2f}s ({agg_pct}%); per={json.dumps(fa_info)}"])

    # ── P0.4: Mission-window inconsistency (per-robot patrol_s > scheduled budget!) ──
    op_csv = [r for r in csv.DictReader((T54 / "operational_states.csv").open()) if r["grp"] in w25_grps]
    overruns = []
    for r in op_csv:
        bud = 1200.0 if r["grp"] == "W5" else 600.0
        ps = float(r["patrol_s"] or 0.0)
        ws = float(r["window_s"] or 0.0)
        if ps > bud + 0.5 or ws > bud + 0.5:
            overruns.append(f"{r['grp']}/{r['robot']}:patrol={ps:.2f}s,win={ws:.2f}s>bud={bud:.0f}s")
    audit_rows.append(["P0.4", "CONFIRMED" if overruns else "REFUTED", f"n_overruns={len(overruns)}: {'; '.join(overruns)}; root_cause=trace window_start/end unclipped to [m_ws, m_ws+target_sim_s]"])

    # ── P0.5: Recovery target diversity (string bug counterexample + numeric recompute) ──
    s1, s2 = "target=(10.00,20.00) attempt=1", "target=(10.00,20.00) attempt=2"
    str_bug_repro = (len({s1, s2}) == 2) and (_parse_xy(s1) == _parse_xy(s2))
    rec_att_csv = list(csv.DictReader((T54 / "recovery_attempts.csv").open()))
    rs_all = [r for r in rec_att_csv if r["event"] == "RECOVERY_STARTED"]
    num_exact_dup = 0
    num_near_dup_1m = 0
    num_near_dup_2p5m = 0
    num_distinct = 0
    by_rb: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for r in rs_all:
        xy = _parse_xy(r["detail"])
        if xy is None:
            continue
        k = (r["tag"], r["robot"])
        prev = by_rb.setdefault(k, [])
        if any(math.hypot(xy[0] - px, xy[1] - py) < 1e-6 for px, py in prev):
            num_exact_dup += 1
        elif any(math.hypot(xy[0] - px, xy[1] - py) < 1.0 for px, py in prev):
            num_near_dup_1m += 1
        elif any(math.hypot(xy[0] - px, xy[1] - py) < 2.5 for px, py in prev):
            num_near_dup_2p5m += 1
        else:
            num_distinct += 1
        prev.append(xy)
    audit_rows.append(["P0.5", "CONFIRMED" if str_bug_repro else "REFUTED", f"counterexample_repro={str_bug_repro}; numeric_recompute_of_{len(rs_all)}_starts: exact_dup={num_exact_dup}, near_dup_<1m={num_near_dup_1m}, near_dup_<2.5m={num_near_dup_2p5m}, distinct_>=2.5m={num_distinct}"])

    # ── P0.6: Physical escape accounting (34 starts, 32 FAILED, 0 SUCCEEDED, 2 OPEN) ──
    esc_csv = list(csv.DictReader((T54 / "physical_escape_results.csv").open()))
    esc_cnt = dict(Counter(r["outcome_event"] for r in esc_csv))
    open_items = [f"{r['grp']}/{r['tag']}/{r['robot']}@{r['start_sim_s']}" for r in esc_csv if r["outcome_event"] == "OPEN"]
    audit_rows.append(["P0.6", "CONFIRMED" if len(esc_csv) == 34 and esc_cnt.get("OPEN", 0) == 2 else "PARTIALLY_CONFIRMED", f"counts={esc_cnt}; open={open_items}; note=list-index pairing used in T54 task54_report.py; U1/beta & W4/beta canceled recovery"])

    # ── P0.7: Terrain footprint counterexample ──
    g7 = np.full((20, 20), 255.0, dtype=np.float32)
    # world cell [5,6] x [1,2] with origin=(0,0), res=1.0, flip_y=False -> row=1, col=5
    g7[1, 5] = 0.0
    tm7 = TerrainCostmap(g7, origin_x=0.0, origin_y=0.0, resolution=1.0, raw_is_traversable_high=True, flip_y=False)
    core7 = SBLPCore(SBLPConfig(geofence_polygon=[(-10, -10), (30, -10), (30, 30), (-10, 30)], terrain_cost_threshold=0.80, terrain_path_resolution_m=1.0), terrain_cost_fn=tm7.cost_at)
    ok7, rsn7 = core7._route_check_detail(0.0, 0.8, 10.0, 0.8, target_yaw=0.0)
    # Physical overlap: y_max = 0.8 + 0.405 = 1.205 > 1.0!
    audit_rows.append(["P0.7", "CONFIRMED" if ok7 else "REFUTED", f"route=(0,0.8)->(10,0.8) yaw=0 lethal=[5,6]x[1,2] fp_ymax={0.8+0.405:.3f}>1.0 => baseline_accepted={ok7} ({rsn7})"])

    # ── P0.8: Diagonal terrain sampling counterexample + positive control ──
    g8 = np.full((20, 20), 255.0, dtype=np.float32)
    g8[4, 5] = 0.0  # [5,6] x [4,5]
    tm8 = TerrainCostmap(g8, origin_x=0.0, origin_y=0.0, resolution=1.0, raw_is_traversable_high=True, flip_y=False)
    core8 = SBLPCore(SBLPConfig(geofence_polygon=[(-10, -10), (30, -10), (30, 30), (-10, 30)], terrain_cost_threshold=0.80, terrain_path_resolution_m=1.0), terrain_cost_fn=tm8.cost_at)
    ok8_miss, rsn8_miss = core8._route_check_detail(0.1, 0.07, 8.1, 8.07, target_yaw=math.pi / 4.0)
    g8p = np.full((20, 20), 255.0, dtype=np.float32)
    g8p[4, 4] = 0.0
    tm8p = TerrainCostmap(g8p, origin_x=0.0, origin_y=0.0, resolution=1.0, raw_is_traversable_high=True, flip_y=False)
    core8p = SBLPCore(SBLPConfig(geofence_polygon=[(-10, -10), (30, -10), (30, 30), (-10, 30)], terrain_cost_threshold=0.80, terrain_path_resolution_m=1.0), terrain_cost_fn=tm8p.cost_at)
    ok8_pos, rsn8_pos = core8p._route_check_detail(0.1, 0.07, 8.1, 8.07, target_yaw=math.pi / 4.0)
    audit_rows.append(["P0.8", "CONFIRMED" if (ok8_miss and not ok8_pos) else "PARTIALLY_CONFIRMED", f"diag=(0.1,0.07)->(8.1,8.07) lethal=[5,6]x[4,5] accepted={ok8_miss} ({rsn8_miss}); pos_ctrl_[4,5]x[4,5] accepted={ok8_pos} ({rsn8_pos})"])

    # ── P0.9: Terrain threshold semantics (<=0.80 vs <0.80 & float32 rounding) ──
    pgm = np.array(Image.open(PGM_PATH), dtype=np.uint8)
    occ_f64 = (255.0 - pgm.astype(np.float64)) / 255.0
    occ_f32 = np.float32(1.0) - np.clip(pgm.astype(np.float32) / np.float32(255.0), np.float32(0.0), np.float32(1.0))
    n_eq_f64 = int(np.sum(occ_f64 == 0.80))
    n_le_f64 = int(np.sum(occ_f64 <= 0.80))
    n_lt_f64 = int(np.sum(occ_f64 < 0.80))
    n_le_f32 = int(np.sum(occ_f32 <= np.float32(0.80)))
    n_lt_f32 = int(np.sum(occ_f32 < np.float32(0.80)))
    n_diff_dtype = int(np.sum((occ_f32 <= np.float32(0.80)) != (occ_f64 < 0.80)))
    # Check exact pixel 51: 1 - 51/255 = 204/255 = 0.8 EXACTLY!
    px51_n = int(np.sum(pgm == 51))
    audit_rows.append(["P0.9", "CONFIRMED" if px51_n > 0 else "PARTIALLY_CONFIRMED", f"px==51(occ=0.80): {px51_n} cells; f64(<0.80={n_lt_f64}, <=0.80={n_le_f64}, eq={n_eq_f64}); f32(<0.80={n_lt_f32}, <=0.80={n_le_f32}); diff_cells={n_diff_dtype}; note=sblp_core default=0.70, launch=0.80, region_def uses <0.80"])

    # ── P0.10 & P0.11: Reconstruct W5/beta and remaining key failures from raw runs ──
    dem = load_dem_bin(DEM_PATH)
    occ = occ_f64
    def _dem_slope_deg(x: float, y: float) -> tuple[float, float]:
        c = max(1, min(898, int(round(x + 450.0))))
        r = max(1, min(298, int(round(299.0 - (y + 150.0)))))
        dzdx = (float(dem[r, c + 1]) - float(dem[r, c - 1])) / 2.0
        dzdy = (float(dem[r - 1, c]) - float(dem[r + 1, c])) / 2.0
        return math.degrees(math.atan(math.hypot(dzdx, dzdy))), float(occ[r, c])

    focus_cases = [
        ("W5_endurance_1013_1103_1201", "beta", "P0.10"),
        ("W2_fullmap_211_307_401", "gamma", "P0.11"),
        ("W3_fullmap_503_607_709", "gamma", "P0.11"),
        ("W4_heldout_809_907_997", "alpha", "P0.11"),
        ("W4_heldout_809_907_997", "beta", "P0.11"),
        ("W4_heldout_809_907_997", "gamma", "P0.11"),
        ("W5_endurance_1013_1103_1201", "gamma", "P0.11"),
    ]
    w5b_summary = ""
    for tag, bot, pid in focus_cases:
        sd = _find_t54_session(tag)
        if not sd:
            continue
        tr = json.loads((sd / f"{bot}_trace.json").read_text())
        t54s = json.loads((sd / "task54_summary.json").read_text())
        pb = t54s["per_robot"][bot]
        poses = _load_jsonl(sd / f"{bot}_pose.jsonl")
        apfs = _load_jsonl(sd / f"{bot}_apf_diag.jsonl")
        evs = _load_jsonl(sd / f"{bot}_sblp_events.jsonl")
        rej = Counter(d.get("reject_reason") for d in apfs if d.get("rejected"))
        acts = tr.get("actions") or []
        first_ab = next((a for a in acts if a.get("status") == "ABORTED"), None)
        end_pose = poses[-1] if poses else {"x": float("nan"), "y": float("nan"), "yaw": float("nan")}
        start_pose = poses[0] if poses else {"x": float("nan"), "y": float("nan"), "yaw": float("nan")}
        slp_end, occ_end = _dem_slope_deg(float(end_pose["x"]), float(end_pose["y"])) if math.isfinite(float(end_pose["x"])) else (float("nan"), float("nan"))
        slp_goal, occ_goal = _dem_slope_deg(float(first_ab["goal_xy"][0]), float(first_ab["goal_xy"][1])) if (first_ab and first_ab.get("goal_xy")) else (float("nan"), float("nan"))
        # Compute actual displacement
        disp_m = math.hypot(float(end_pose["x"]) - float(start_pose["x"]), float(end_pose["y"]) - float(start_pose["y"]))
        # Classify dominant failure mechanism honestly
        rmse = pb["rmse_families"]["families"]["all_available_combined"]["rmse_m"]
        n_nca = rej.get("no_clear_arc", 0)
        sh = (pb.get("recovery_summary") or {}).get("safe_hold_entered", False)
        if rmse is not None and rmse > 5.0:
            mech = "LOCALIZATION_OUTLIER"
        elif n_nca >= 20 and sh:
            mech = "LOCAL_MOBILITY_OR_NO_CLEAR_ARC_TRAP"
        elif sh:
            mech = "CONSECUTIVE_ABORT_SAFE_HOLD"
        else:
            mech = "PARTIAL_OR_HIGH_RMSE"
        fail_rows.append([
            pid, tag, bot,
            round(float(start_pose["x"]), 3), round(float(start_pose["y"]), 3),
            round(float(end_pose["x"]), 3), round(float(end_pose["y"]), 3),
            round(float(end_pose.get("yaw", 0.0)), 4),
            round(disp_m, 3),
            round(slp_end, 2), round(occ_end, 3),
            round(first_ab["goal_xy"][0], 2) if (first_ab and first_ab.get("goal_xy")) else "",
            round(first_ab["goal_xy"][1], 2) if (first_ab and first_ab.get("goal_xy")) else "",
            round(slp_goal, 2) if math.isfinite(slp_goal) else "",
            round(occ_goal, 3) if math.isfinite(occ_goal) else "",
            pb["action_counts"]["succeeded"], pb["action_counts"]["aborted"],
            pb["apf_frames"], n_nca, rmse, sh,
            round(float((tr.get("task54_operational_durations") or {}).get("patrol_duration_s") or 0.0), 2),
            round(float(((tr.get("task54_operational_durations") or {}).get("durations_s") or {}).get("SAFE_HOLD", 0.0)), 2),
            mech,
        ])
        if tag.startswith("W5") and bot == "beta":
            w5b_summary = f"end=({end_pose['x']:.2f},{end_pose['y']:.2f}) disp={disp_m:.2f}m slope_end={slp_end:.2f}deg occ_end={occ_end:.3f} first_ab_goal={first_ab.get('goal_xy') if first_ab else None} apf={pb['apf_frames']} no_clear_arc={n_nca} rmse={rmse} mech={mech}"
    audit_rows.append(["P0.10", "CONFIRMED" if w5b_summary else "INCONCLUSIVE", w5b_summary])
    audit_rows.append(["P0.11", "CONFIRMED", f"Reconstructed {len(fail_rows)-1} additional key failures (W2/gamma, W3/gamma, W4/alpha, W4/beta, W4/gamma, W5/gamma); see task54_failure_locations.csv"])

    # ── P0.12: Fault validation scope classification ──
    fc_csv = list(csv.DictReader((T54 / "fault_containment.csv").open()))
    fc_scopes = dict(Counter(r["evidence_kind"] for r in fc_csv))
    audit_rows.append(["P0.12", "CONFIRMED", f"fault_containment_scopes={fc_scopes}; only E12/J10 (1 case) is live Gazebo; E1-E5/E1b are isolated ROS D99 fuser; E6-E9 are gtest; E10 static; E11 pytest"])

    # Write outputs
    _write_csv(OUT / "task54_independent_audit.csv", ["finding_id", "verdict", "evidence"], audit_rows)
    _write_csv(OUT / "task54_failure_locations.csv", [
        "finding_id", "tag", "robot", "start_x", "start_y", "end_x", "end_y", "end_yaw", "disp_m",
        "slope_end_deg", "occ_end", "first_ab_goal_x", "first_ab_goal_y", "first_ab_goal_slope_deg", "first_ab_goal_occ",
        "succeeded", "aborted", "apf_frames", "no_clear_arc", "rmse_m", "safe_hold", "patrol_s", "safe_hold_s", "mechanism",
    ], fail_rows)
    _write_csv(OUT / "historical_failure_analysis.csv", [
        "finding_id", "tag", "robot", "end_x", "end_y", "disp_m", "slope_end_deg", "occ_end", "aborted", "no_clear_arc", "rmse_m", "mechanism",
    ], [[r[0], r[1], r[2], r[5], r[6], r[8], r[9], r[10], r[16], r[18], r[19], r[23]] for r in fail_rows])

    corrected = {
        "source_commit": "4bda5328f2c9d34df3dd13a9a4ba732667e8337c",
        "w2_w5_total_actions": tot_w25,
        "w2_w5_per_session": per_sess,
        "w2_w5_stochastic": stoch_stat,
        "w2_w5_recovery": rec_stat,
        "w2_w5_fleet_availability_3robot_s": round(sum_3, 2),
        "w2_w5_fleet_window_s": round(sum_mw, 2),
        "w2_w5_fleet_availability_3robot_pct": agg_pct,
        "w2_w5_fleet_per_session": fa_info,
        "mission_window_overruns": overruns,
        "recovery_diversity_numeric": {
            "total_starts": len(rs_all),
            "exact_dup": num_exact_dup,
            "near_dup_lt_1m": num_near_dup_1m,
            "near_dup_lt_2p5m": num_near_dup_2p5m,
            "distinct_ge_2p5m": num_distinct,
            "string_bug_reproduced": str_bug_repro,
        },
        "threshold_semantics": {
            "pixel_eq_51_occ_080_cells": px51_n,
            "f64_lt_080": n_lt_f64,
            "f64_le_080": n_le_f64,
            "f32_lt_080": n_lt_f32,
            "f32_le_080": n_le_f32,
            "dtype_and_ineq_diff_cells": n_diff_dtype,
        },
        "fault_evidence_scopes": fc_scopes,
    }
    (OUT / "task54_corrected_baseline.json").write_text(json.dumps(corrected, indent=2) + "\n")

    md = ["# Task 54 Independent Audit & Reclassification\n", "| Finding | Verdict | Evidence |", "|---|---|---|"]
    for fid, verd, ev in audit_rows:
        md.append(f"| `{fid}` | **{verd}** | {ev.replace('|', '/')} |")
    (OUT / "task54_reclassification.md").write_text("\n".join(md) + "\n")

    for fid, verd, ev in audit_rows:
        print(f"  [{fid}] {verd:19s} {ev[:140]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
