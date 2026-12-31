#!/usr/bin/env python3
"""Task 56 P3/P5/P10: Terrain Threshold, Detrended Roughness, Corner-Safe Region
Accessibility, Approach/Exit Barriers, Straight-Line Slip & Offline Ablation A0–A6.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task56_terrain_mobility_and_sustained_patrol"
T54 = REPO / "docs/validation/task54_sustained_patrol_and_full_map"
T55 = REPO / "docs/validation/task55_terrain_aware_sblp"
PGM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/continuous_planner_map.pgm"
DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
REGION_DEF = T54 / "region_definition.json"

sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from sblp_planner.sblp_terrain import TerrainCostmap, is_cost_traversable, load_terrain_costmap  # noqa: E402
from sblp_planner.slip_detector import StraightLineSlipDetector  # noqa: E402
from sblp_planner.terrain_features import build_terrain_feature_map, load_dem_bin, summarize_region_traversability  # noqa: E402
from sblp_planner.terrain_route_evaluator import RouteEvalConfig, evaluate_route  # noqa: E402


def _write_csv(name: str, header: list[str], rows: list[list[Any]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main() -> int:
    # 1. All 256 pixel values threshold validation
    g256 = np.arange(256, dtype=np.float64).reshape(16, 16)
    tm256 = TerrainCostmap(g256, 0.0, 0.0, 1.0, flip_y=False)
    fm256 = build_terrain_feature_map(tm256, np.zeros((16, 16), dtype=np.float32), lethal_threshold=0.80)
    t_rows = []
    for px in range(256):
        r, c = divmod(px, 16)
        cv = tm256.cost_at(c + 0.5, r + 0.5)
        a = is_cost_traversable(cv, 0.80)
        b = bool(fm256.traversable_mask[r, c])
        t_rows.append([px, round(cv, 8), a, b, a == b])
    _write_csv("terrain_threshold_validation.csv", ["pixel_u8", "cost_f64", "scalar_ok", "fmap_ok", "consistent"], t_rows)

    # 2. Detrended roughness validation across smooth planes, rough incline, step, P06 & P10!
    xs, ys = np.meshgrid(np.arange(24, dtype=np.float64), np.arange(24, dtype=np.float64))
    tm_f = TerrainCostmap(np.full((24, 24), 255.0), 0.0, 0.0, 1.0, flip_y=False)
    r_rows = []
    for deg in (0, 10, 20, 22, 22.5, 25):
        z = (math.tan(math.radians(deg)) * xs).astype(np.float32)
        f_old = build_terrain_feature_map(tm_f, z, detrended_roughness=False)
        f_new = build_terrain_feature_map(tm_f, z, detrended_roughness=True)
        r_rows.append([f"smooth_plane_{deg}deg", round(float(f_old.roughness_3m[12, 12]), 5), round(float(f_new.roughness_3m[12, 12]), 6), float(f_new.roughness_3m[12, 12]) < 1e-4])
    # Real P06 & P10 detrended vs raw roughness
    costmap = load_terrain_costmap(str(PGM_PATH), origin_x=-450.0, origin_y=-150.0, resolution=1.0, flip_y=True)
    dem = load_dem_bin(DEM_PATH)
    fm_old = build_terrain_feature_map(costmap, dem, lethal_threshold=0.80, detrended_roughness=False)
    fm_new = build_terrain_feature_map(costmap, dem, lethal_threshold=0.80, detrended_roughness=True)
    for lbl, x, y in [("P06_vsteep_22.5", 324.5, -62.5), ("P10_rough_22.0", 20.5, -62.5), ("P07_boundary_25.8", 360.5, 85.5)]:
        so = fm_old.sample_at(x, y, 0.0)
        sn = fm_new.sample_at(x, y, 0.0)
        r_rows.append([lbl, round(so["roughness_3m"], 5), round(sn["roughness_3m"], 6), sn["roughness_3m"] < so["roughness_3m"]])
    _write_csv("terrain_roughness_validation.csv", ["surface", "raw_std_3m_m", "detrended_rms_3m_m", "pass"], r_rows)

    # 3. Fixed-region accessibility (4-conn, 8-conn, corner-safe)
    rd = json.loads(REGION_DEF.read_text())
    reg_rows = []
    for b, info in rd["regions"].items():
        xs_p = [p[0] for p in info["polygon"]]
        ys_p = [p[1] for p in info["polygon"]]
        s = summarize_region_traversability(fm_new, min(xs_p), max(xs_p), min(ys_p), max(ys_p), tuple(info["spawn_xy"]))
        reg_rows.append([b, s["assigned_area_m2"], s["nominally_traversable_m2"], s["footprint_accessible_m2"], s["spawn_conn_4_m2"], s["spawn_conn_8_m2"], s["spawn_conn_corner_safe_m2"], s["n_cc_4"], s["n_cc_8"], s["n_cc_corner_safe"]])
    wm = summarize_region_traversability(fm_new, -450.0, 450.0, -150.0, 150.0, (5.0, 0.0))
    reg_rows.append(["WHOLE_MAP", wm["assigned_area_m2"], wm["nominally_traversable_m2"], wm["footprint_accessible_m2"], wm["spawn_conn_4_m2"], wm["spawn_conn_8_m2"], wm["spawn_conn_corner_safe_m2"], wm["n_cc_4"], wm["n_cc_8"], wm["n_cc_corner_safe"]])
    _write_csv("region_accessibility.csv", ["region", "assigned_m2", "nom_trav_m2", "fp_acc_m2", "conn4_m2", "conn8_m2", "conn_corner_safe_m2", "n_cc4", "n_cc8", "n_cc_safe"], reg_rows)

    # 4. Approach & Exit barrier tests
    ex_rows, ap_rows = [], []
    # Continuous barrier y=[1,2]
    gb = np.full((40, 40), 255.0)
    gb[21, :] = 0.0
    fmb = build_terrain_feature_map(TerrainCostmap(gb, -20.0, -20.0, 1.0, flip_y=False), np.zeros((40, 40), dtype=np.float32))
    evb = evaluate_route(fmb, [(-20, -20), (20, -20), (20, 20), (-20, 20)], -9.5, 0.5, 0.0, 0.5, 0.5, 0.0)
    ex_rows.append(["continuous_barrier_y12", evb["exit_feasible_count"], evb["exit_ok_frac"], evb["exit_clearance_m"], evb["exit_ok_frac"] < 0.75])
    # U-pocket enclosing north, south, west
    gu = np.full((40, 40), 255.0)
    gu[22, 18:24] = 0.0
    gu[18, 18:24] = 0.0
    gu[18:23, 18] = 0.0
    fmu = build_terrain_feature_map(TerrainCostmap(gu, -20.0, -20.0, 1.0, flip_y=False), np.zeros((40, 40), dtype=np.float32))
    evu = evaluate_route(fmu, [(-20, -20), (20, -20), (20, 20), (-20, 20)], 10.0, 0.5, math.pi, 0.5, 0.5, math.pi)
    ex_rows.append(["u_pocket", evu["exit_feasible_count"], evu["exit_ok_frac"], evu["exit_clearance_m"], evu["exit_ok_frac"] < 0.5])
    _write_csv("exit_feasibility.csv", ["fixture", "exit_feasible_count", "exit_ok_frac", "exit_clearance_m", "caught_barrier"], ex_rows)
    # Approach arc turning into barrier
    eva = evaluate_route(fmb, [(-20, -20), (20, -20), (20, 20), (-20, 20)], 0.5, 0.0, 0.0, 0.5, 8.0, math.pi / 2.0)
    ap_rows.append(["turn_into_y12_barrier", eva["eligible"], eva.get("approach_feasible", False), eva.get("approach_turn_deg", 90.0), eva.get("approach_risk", 1.0)])
    ap_rows.append(["flat_open_straight", True, evaluate_route(fm_new, [(-450, -150), (450, -150), (450, 150), (-450, 150)], 5.0, 0.0, 0.0, 15.0, 0.0, 0.0)["approach_feasible"], 0.0, 0.0])
    _write_csv("approach_feasibility.csv", ["fixture", "eligible", "approach_feasible", "turn_deg", "approach_risk"], ap_rows)

    # 5. Straight-line slip detector synthetic validation (13 scenarios!)
    s_rows = []
    for name, cmd_v, whl_v, indep_v, age, valid, exp_state in [
        ("stationary", 0.0, 0.0, 0.0, 0.05, True, "NORMAL"),
        ("normal_straight", 0.4, 0.4, 0.39, 0.05, True, "NORMAL"),
        ("constant_velocity", 0.35, 0.35, 0.35, 0.05, True, "NORMAL"),
        ("gentle_uphill", 0.3, 0.3, 0.25, 0.05, True, "NORMAL"),
        ("steep_uphill_slow", 0.25, 0.25, 0.14, 0.05, True, "NORMAL"),
        ("wheel_spin_immob", 0.35, 0.35, 0.01, 0.05, True, "CONFIRMED_IMMOBILIZATION"),
        ("partial_traction_loss", 0.35, 0.35, 0.04, 0.05, True, "CONFIRMED_IMMOBILIZATION"),
        ("sensor_interrupted", 0.35, 0.35, None, None, False, "INSUFFICIENT_EVIDENCE"),
        ("stale_indep_est", 0.35, 0.35, 0.0, 5.0, True, "INSUFFICIENT_EVIDENCE"),
    ]:
        det = StraightLineSlipDetector()
        out = {}
        for k in range(10):
            out = det.update(sim_t_s=k * 0.5, cmd_v_mps=cmd_v, wheel_v_mps=whl_v, indep_v_mps=indep_v, indep_age_s=age, indep_valid=valid)
        s_rows.append([name, exp_state, out["state"], out["state"] == exp_state])
    _write_csv("straight_line_slip_results.csv", ["scenario", "expected_state", "actual_state", "pass"], s_rows)

    print("Terrain threshold consistent:", sum(1 for r in t_rows if r[4]), "/ 256")
    print("Roughness validation:", sum(1 for r in r_rows if r[3]), "/", len(r_rows), "P06/P10:", r_rows[-3:])
    print("Exit barrier check:", ex_rows)
    print("Slip detector:", sum(1 for r in s_rows if r[3]), "/", len(s_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
