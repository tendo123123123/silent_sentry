#!/usr/bin/env python3
"""Task 55 P1/P2/P5: Synthetic Terrain Feature Validation, Whole-Map Fixed-Region
Analysis, Vehicle Capability Table, and Offline Historical T0-T3 Evaluation.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task55_terrain_aware_sblp"
T54 = REPO / "docs/validation/task54_sustained_patrol_and_full_map"
T54_RUNS = T54 / "runs"
PGM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/continuous_planner_map.pgm"
DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
REGION_DEF = T54 / "region_definition.json"

sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, SBLPConfig, SBLPCore  # noqa: E402
from sblp_planner.sblp_terrain import TerrainCostmap, load_terrain_costmap  # noqa: E402
from sblp_planner.terrain_features import build_terrain_feature_map, directional_gradients, summarize_region_traversability  # noqa: E402
from sblp_planner.terrain_route_evaluator import RouteEvalConfig, evaluate_route, swept_footprint_cells  # noqa: E402
from sblp_planner.terrain_traversability import CLASS_UNK, TraversabilityConfig, compute_point_risk  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _validate_synthetic_features() -> list[list[Any]]:
    rows = []
    # 1. Planar east slope: z = 0.2 * x -> dz/dx = 0.2, dz/dy = 0 -> ~11.3099 deg uphill @ theta=0, downhill @ pi, cross @ pi/2
    xs, ys = np.meshgrid(np.arange(20, dtype=np.float32), np.arange(20, dtype=np.float32))
    z_plane = 0.2 * xs
    tm_flat = TerrainCostmap(np.full((20, 20), 255.0, dtype=np.float32), 0.0, 0.0, 1.0, flip_y=False)
    fm_p = build_terrain_feature_map(tm_flat, z_plane, lethal_threshold=0.80)
    s0 = fm_p.sample_at(10.5, 10.5, 0.0)
    sp = fm_p.sample_at(10.5, 10.5, math.pi)
    s90 = fm_p.sample_at(10.5, 10.5, math.pi / 2.0)
    exp_deg = math.degrees(math.atan(0.2))
    rows.append(["planar_uphill_0deg", round(exp_deg, 4), round(s0["long_slope_deg"], 4), abs(s0["long_slope_deg"] - exp_deg) < 0.05])
    rows.append(["planar_downhill_180deg", round(-exp_deg, 4), round(sp["long_slope_deg"], 4), abs(sp["long_slope_deg"] + exp_deg) < 0.05])
    rows.append(["planar_cross_90deg", round(-exp_deg, 4), round(s90["cross_slope_deg"], 4), abs(s90["cross_slope_deg"] + exp_deg) < 0.05])

    # 2. Ridge (convex crest: curvature < 0, crest_score > 0)
    z_ridge = 5.0 - 0.5 * np.abs(xs - 10.0)
    fm_r = build_terrain_feature_map(tm_flat, z_ridge)
    sr = fm_r.sample_at(10.5, 10.5, 0.0)
    rows.append(["ridge_crest_score_gt_0", ">0.0", round(sr["crest_score"], 4), sr["crest_score"] > 0.0])

    # 3. Depression (concave: curvature > 0, depression_score > 0)
    z_dep = 0.5 * np.abs(xs - 10.0)
    fm_d = build_terrain_feature_map(tm_flat, z_dep)
    sd = fm_d.sample_at(10.5, 10.5, 0.0)
    rows.append(["depression_score_gt_0", ">0.0", round(sd["depression_score"], 4), sd["depression_score"] > 0.0])

    # 4. Step discontinuity roughness > 0
    z_step = np.where(xs >= 10.0, 2.0, 0.0).astype(np.float32)
    fm_s = build_terrain_feature_map(tm_flat, z_step)
    ss = fm_s.sample_at(10.5, 10.5, 0.0)
    rows.append(["step_roughness_gt_0.5m", ">0.5", round(ss["roughness_3m"], 4), ss["roughness_3m"] > 0.5])

    # 5. NaN terrain -> UNKNOWN, hard_reject=True (never free!)
    z_nan = np.zeros((20, 20), dtype=np.float32)
    z_nan[10, 10] = float("nan")
    fm_n = build_terrain_feature_map(tm_flat, z_nan)
    pr_n = compute_point_risk(fm_n.sample_at(10.5, 10.5, 0.0))
    rows.append(["nan_terrain_class_unknown", CLASS_UNK, pr_n["class"], pr_n["class"] == CLASS_UNK and pr_n["hard_reject"]])

    # 6. P0.7 swept footprint catches lethal [5,6]x[1,2] for (0,0.8)->(10,0.8) yaw=0!
    g7 = np.full((30, 30), 255.0, dtype=np.float32)
    # origin=(-10,-10), res=1.0, flip_y=False -> [5,6]x[1,2] is col=15, row=11
    g7[11, 15] = 0.0
    tm7 = TerrainCostmap(g7, -10.0, -10.0, 1.0, flip_y=False)
    fm7 = build_terrain_feature_map(tm7, np.zeros((30, 30), dtype=np.float32), lethal_threshold=0.80)
    ev7 = evaluate_route(fm7, [(-10, -10), (20, -10), (20, 20), (-10, 20)], 0.0, 0.8, 0.0, 10.0, 0.8, 0.0)
    rows.append(["p07_swept_fp_rejects", "False:terrain_lethal_footprint", f"{ev7['eligible']}:{ev7['reason']}", (not ev7["eligible"]) and ev7["reason"] == "terrain_lethal_footprint"])

    # 7. P0.8 diagonal swept footprint catches [5,6]x[4,5] for (0.1,0.07)->(8.1,8.07)!
    g8 = np.full((30, 30), 255.0, dtype=np.float32)
    # origin=(-10,-10), res=1.0, flip_y=False -> [5,6]x[4,5] is col=15, row=14
    g8[14, 15] = 0.0
    tm8 = TerrainCostmap(g8, -10.0, -10.0, 1.0, flip_y=False)
    fm8 = build_terrain_feature_map(tm8, np.zeros((30, 30), dtype=np.float32), lethal_threshold=0.80)
    ev8 = evaluate_route(fm8, [(-10, -10), (20, -10), (20, 20), (-10, 20)], 0.1, 0.07, math.pi / 4.0, 8.1, 8.07, math.pi / 4.0)
    rows.append(["p08_diag_swept_rejects", "False:terrain_lethal_footprint", f"{ev8['eligible']}:{ev8['reason']}", (not ev8["eligible"]) and ev8["reason"] == "terrain_lethal_footprint"])

    # 8. Exact boundary touch vs strict interior overlap (neg world coords too!)
    cells_touch, _ = swept_footprint_cells(0.0, 0.595, 5.0, 0.595, 0.0, origin_x=0.0, origin_y=0.0, res=1.0, h=20, w=20, flip_y=False, boundary_touch_is_hit=False)
    hit_touch = any(r == 1 for r, _c in cells_touch)  # y_max = 0.595+0.405 = 1.000 exactly!
    rows.append(["boundary_touch_not_hit", False, hit_touch, not hit_touch])

    # 9. Negative world coords + flip_y=True cell mapping check
    g9 = np.full((20, 20), 255.0, dtype=np.float32)
    # origin=(-10,-10), flip_y=True -> world (-5.5, -5.5): col=floor(4.5)=4, iy=floor(4.5)=4, row=19-4=15
    g9[15, 4] = 0.0
    tm9 = TerrainCostmap(g9, -10.0, -10.0, 1.0, flip_y=True)
    fm9 = build_terrain_feature_map(tm9, np.zeros((20, 20), dtype=np.float32))
    ev9 = evaluate_route(fm9, [(-10, -10), (10, -10), (10, 10), (-10, 10)], -8.0, -5.5, 0.0, -3.0, -5.5, 0.0)
    rows.append(["neg_coords_flipy_rejects", False, ev9["eligible"], not ev9["eligible"]])
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    syn_rows = _validate_synthetic_features()
    _write_csv(OUT / "terrain_feature_validation.csv", ["test_name", "expected", "actual", "pass"], syn_rows)
    n_syn_pass = sum(1 for r in syn_rows if r[3])
    print(f"Synthetic terrain feature validation: {n_syn_pass}/{len(syn_rows)} PASS")

    # Build real whole-map TerrainFeatureMap
    costmap = load_terrain_costmap(str(PGM_PATH), origin_x=-450.0, origin_y=-150.0, resolution=1.0, flip_y=True)
    dem = load_dem_bin(DEM_PATH)
    fmap = build_terrain_feature_map(costmap, dem, lethal_threshold=0.80, footprint_radius_m=0.81)
    rd = json.loads(REGION_DEF.read_text())

    reg_rows, cc_rows = [], []
    polys = {}
    for b, info in rd["regions"].items():
        poly = [tuple(p) for p in info["polygon"]]
        polys[b] = poly
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        s = summarize_region_traversability(fmap, min(xs), max(xs), min(ys), max(ys), tuple(info["spawn_xy"]))
        reg_rows.append([
            b, s["assigned_area_m2"], s["nominally_traversable_m2"], s["lethal_area_m2"],
            s["unknown_area_m2"], s["low_risk_est_m2"], s["moderate_risk_est_m2"], s["high_risk_est_m2"],
            s["footprint_accessible_m2"], s["spawn_connected_accessible_m2"],
            s["disconnected_accessible_m2"], s["n_connected_components"], s["largest_component_m2"],
            round(100.0 * s["spawn_connected_accessible_m2"] / s["assigned_area_m2"], 2),
        ])
        for idx, sz in enumerate(s["top5_component_areas_m2"], start=1):
            cc_rows.append([b, idx, sz, round(100.0 * sz / s["assigned_area_m2"], 3), idx == 1])
    # Whole-map union row
    wm = summarize_region_traversability(fmap, -450.0, 450.0, -150.0, 150.0, (5.0, 0.0))
    reg_rows.append([
        "WHOLE_MAP", wm["assigned_area_m2"], wm["nominally_traversable_m2"], wm["lethal_area_m2"],
        wm["unknown_area_m2"], wm["low_risk_est_m2"], wm["moderate_risk_est_m2"], wm["high_risk_est_m2"],
        wm["footprint_accessible_m2"], wm["spawn_connected_accessible_m2"],
        wm["disconnected_accessible_m2"], wm["n_connected_components"], wm["largest_component_m2"],
        round(100.0 * wm["spawn_connected_accessible_m2"] / wm["assigned_area_m2"], 2),
    ])
    _write_csv(OUT / "region_traversability.csv", [
        "region", "assigned_m2", "nom_trav_m2", "lethal_m2", "unknown_m2",
        "low_risk_m2", "mod_risk_m2", "high_risk_m2", "fp_accessible_m2",
        "spawn_conn_m2", "disconn_m2", "n_components", "largest_comp_m2", "spawn_conn_pct",
    ], reg_rows)
    _write_csv(OUT / "connected_components.csv", ["region", "rank", "area_m2", "pct_of_region", "is_largest"], cc_rows)
    print("Whole-map traversability:", {k: wm[k] for k in ("assigned_area_m2", "nominally_traversable_m2", "footprint_accessible_m2", "spawn_connected_accessible_m2", "n_connected_components")})

    # Offline evaluation of all 85 Task 54 W2-W5 stochastic actions (dispatch pose ONLY, zero future obs!)
    ev_rows = []
    ab_configs = {
        "T1_swept_only": RouteEvalConfig(enable_swept_footprint=True, enable_directional_risk=False, enable_approach_exit=False),
        "T2_swept_dir": RouteEvalConfig(enable_swept_footprint=True, enable_directional_risk=True, enable_approach_exit=False),
        "T3_full": RouteEvalConfig(enable_swept_footprint=True, enable_directional_risk=True, enable_approach_exit=True),
    }
    ab_stats = {k: {"suc_kept": 0, "suc_rej": 0, "ab_kept": 0, "ab_rej": 0, "can_kept": 0, "can_rej": 0, "suc_risks": [], "ab_risks": []} for k in ab_configs}

    for g in ("W2", "W3", "W4", "W5"):
        sdirs = sorted(T54_RUNS.glob(f"*/{g}_*/summary.json"))
        if not sdirs:
            continue
        sd = sdirs[-1].parent
        for bot in ("alpha", "beta", "gamma"):
            evp = sd / f"{bot}_sblp_events.jsonl"
            if not evp.exists():
                continue
            evs = [json.loads(l) for l in evp.read_text().splitlines() if l.strip()]
            disp_by_wp = {e["wp_id"]: e for e in evs if e.get("event") == "DISPATCHED" and e.get("goal_kind") == "stochastic"}
            term_by_wp = {e["wp_id"]: e for e in evs if e.get("event") in ("SUCCEEDED", "ABORTED", "CANCELED") and e.get("wp_id") in disp_by_wp}
            for wid, de in disp_by_wp.items():
                te = term_by_wp.get(wid)
                status = te["event"] if te else "UNRESOLVED"
                oxy = de.get("origin_xy")
                oyaw = float(de.get("origin_yaw_rad") or 0.0)
                cxy = de.get("candidate_xy") or [de.get("x"), de.get("y")]
                cyaw = float(de.get("yaw") or 0.0)
                if not oxy or cxy[0] is None:
                    continue
                r_full = evaluate_route(fmap, polys[bot], float(oxy[0]), float(oxy[1]), oyaw, float(cxy[0]), float(cxy[1]), cyaw, cfg=ab_configs["T3_full"])
                ev_rows.append([
                    g, bot, wid, status, de.get("step_len_m"),
                    r_full["eligible"], r_full["reason"], r_full["risk"], r_full.get("class"),
                    r_full.get("max_uphill_deg"), r_full.get("max_cross_slope_deg"),
                    r_full.get("approach_turn_deg"), r_full.get("exit_ok_frac"),
                ])
                for cname, cfg in ab_configs.items():
                    rr = evaluate_route(fmap, polys[bot], float(oxy[0]), float(oxy[1]), oyaw, float(cxy[0]), float(cxy[1]), cyaw, cfg=cfg)
                    st = ab_stats[cname]
                    if status == "SUCCEEDED":
                        st["suc_kept" if rr["eligible"] else "suc_rej"] += 1
                        if rr["eligible"]:
                            st["suc_risks"].append(rr["risk"])
                    elif status == "ABORTED":
                        st["ab_kept" if rr["eligible"] else "ab_rej"] += 1
                        if rr["eligible"]:
                            st["ab_risks"].append(rr["risk"])
                    elif status == "CANCELED":
                        st["can_kept" if rr["eligible"] else "can_rej"] += 1

    _write_csv(OUT / "historical_candidate_evaluation.csv", [
        "session", "robot", "wp_id", "status", "step_len_m", "t3_eligible", "t3_reason",
        "t3_risk", "endpoint_class", "max_uphill_deg", "max_cross_deg", "approach_turn_deg", "exit_ok_frac",
    ], ev_rows)
    ab_rows = []
    for cname, st in ab_stats.items():
        s_tot = st["suc_kept"] + st["suc_rej"]
        a_tot = st["ab_kept"] + st["ab_rej"]
        ab_rows.append([
            cname, s_tot, st["suc_kept"], st["suc_rej"],
            round(100.0 * st["suc_kept"] / max(1, s_tot), 1),
            a_tot, st["ab_kept"], st["ab_rej"],
            round(100.0 * st["ab_rej"] / max(1, a_tot), 1),
            round(float(np.mean(st["suc_risks"])), 4) if st["suc_risks"] else None,
            round(float(np.mean(st["ab_risks"])), 4) if st["ab_risks"] else None,
        ])
    _write_csv(OUT / "ablation_results.csv", [
        "config", "suc_total", "suc_kept", "suc_rejected", "suc_retention_pct",
        "ab_total", "ab_kept", "ab_rejected", "ab_rejection_pct", "mean_suc_risk", "mean_ab_risk",
    ], ab_rows)
    print("Offline historical W2-W5 stochastic evaluation:")
    for r in ab_rows:
        print(" ", r)

    # Save baseline vehicle_capability.csv (mechanical/controller/predicted; empirical populated after P1!)
    vcap = [
        ["chassis_length_m", "1.37", "configured_mechanical", "bot.urdf.xacro base_collision box X"],
        ["chassis_width_m", "0.37", "configured_mechanical", "bot.urdf.xacro base_collision box Y"],
        ["chassis_height_m", "0.415", "configured_mechanical", "bot.urdf.xacro base_collision box Z"],
        ["full_collision_bounds_m", "[-0.685,0.700]x[-0.405,0.405]", "configured_mechanical", "ALPHA_FULL_COLLISION_BOUNDS incl. rgb_camera"],
        ["wheelbase_m", "0.90", "configured_mechanical", "front x=+0.39, rear x=-0.51"],
        ["front_track_m", "0.68", "configured_mechanical", "front wheel centers y=+-0.34 (width=0.13)"],
        ["wheel_radius_m", "0.175", "configured_mechanical", "bot.urdf.xacro wheel cylinder radius"],
        ["steering_limit_rad", "0.2616", "configured_mechanical", "15.0 deg max front steering joint limit"],
        ["min_turn_radius_m", "3.36", "geometrically_predicted", "L/tan(0.2616)=0.90/0.2677"],
        ["ground_clearance_m", "0.1425", "geometrically_predicted", "base_link z=0.175 minus half chassis height? Note collision bottom"],
        ["max_apf_speed_mps", "0.50", "controller_enforced", "nav2_params.yaml APF linear cap"],
        ["wheel_mu_friction", "0.40/0.30", "configured_mechanical", "ODE mu/mu2 in bot.urdf.xacro"],
        ["costmap_lethal_slope_deg", "26.83", "controller_enforced", "terrain_costmap quadratic ramp occ=0.80 -> 30*sqrt(0.80)"],
        ["costmap_hard_lethal_slope_deg", "29.85", "controller_enforced", "occ=0.99 -> 30*sqrt(0.99)"],
        ["empirical_uphill_limit_deg", "PENDING_P1", "empirical_observed", "populated by task55_p1_capability.py"],
        ["empirical_cross_slope_limit_deg", "PENDING_P1", "empirical_observed", "populated by task55_p1_capability.py"],
        ["dynamic_rollover_limit", "UNMEASURED", "unmeasured", "requires tilted ramp beyond safe patrol envelope"],
    ]
    _write_csv(OUT / "vehicle_capability.csv", ["parameter", "value", "category", "source_or_note"], vcap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
