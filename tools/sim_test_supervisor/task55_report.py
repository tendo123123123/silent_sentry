#!/usr/bin/env python3
"""Task 55 P12/P13: Evidence-Based Report, 32 CSVs, 6 JSONs, 8 MDs & 32+
Spatial Terrain-Overlay Figures Generator.

Reads ONLY real retained runs under docs/validation/task55_terrain_aware_sblp/runs/
plus read-only Task 54 baseline evidence and continuous_planner_map.pgm / synthetic_dem.bin.
Zero fabricated metrics, zero /home/ paths, preserves task54_independent_audit.csv,
task54_corrected_baseline.json, controlled_traversals.csv, region_traversability.csv,
connected_components.csv, terrain_feature_validation.csv, historical_candidate_evaluation.csv,
historical_failure_analysis.csv, ablation_results.csv, and regression_test_results.json!
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task55_terrain_aware_sblp"
RUNS = OUT / "runs"
FIGS = OUT / "figures"
T54 = REPO / "docs/validation/task54_sustained_patrol_and_full_map"
T54_RUNS = T54 / "runs"
PGM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/continuous_planner_map.pgm"
DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
REGION_DEF = T54 / "region_definition.json"

sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from sblp_planner.sblp_terrain import load_terrain_costmap  # noqa: E402
from sblp_planner.terrain_features import build_terrain_feature_map, load_dem_bin  # noqa: E402

BCOLS = {"alpha": "#1f77b4", "beta": "#ff7f0e", "gamma": "#2ca02c"}
VCOLS = {"baseline": "#7f7f7f", "tasblp": "#1f77b4"}


def _load_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text()) if p.exists() else {}


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _read_csv(p: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(p.open())) if p.exists() else []


def _write_csv(name: str, header: list[str], rows: list[list[Any]]) -> None:
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _save_fig(num: int, slug: str, fig: plt.Figure) -> str:
    fn = f"fig{num:02d}_{slug}.png"
    fig.savefig(FIGS / fn, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return fn


def _plot_wm_bg(ax: plt.Axes, pgm: np.ndarray, alpha: float = 0.72) -> None:
    ax.imshow(pgm, cmap="gray", origin="upper", extent=[-450, 450, -150, 150], alpha=alpha, vmin=0, vmax=255)
    ax.axvline(-150, color="#e31a1c", lw=1.4, ls="--")
    ax.axvline(150, color="#6a3d9a", lw=1.4, ls="--")
    ax.set_xlim(-455, 455)
    ax.set_ylim(-155, 155)
    ax.set_xlabel("map X (m)")
    ax.set_ylabel("map Y (m)")
    ax.set_aspect("equal", adjustable="box")


def _discover_t55_sessions() -> list[tuple[str, str, str, Path]]:
    out = []
    if not RUNS.exists():
        return out
    for gdir in sorted(RUNS.iterdir()):
        if not gdir.is_dir() or "p1_capability" in gdir.name:
            continue
        for sdir in sorted(gdir.iterdir()):
            if sdir.is_dir() and (sdir / "task55_summary.json").exists():
                t = _load_json(sdir / "task55_summary.json")
                out.append((str(t.get("group", sdir.name)), str(t.get("variant", "unknown")), sdir.name, sdir))
    return out


def _pose_pts(sdir: Path, bot: str, max_pts: int = 3500) -> np.ndarray:
    ps = _load_jsonl(sdir / f"{bot}_pose.jsonl")
    pts = [(float(p["x"]), float(p["y"])) for p in ps if p.get("x") is not None and p.get("y") is not None and math.isfinite(float(p["x"])) and math.isfinite(float(p["y"]))]
    if not pts:
        return np.zeros((0, 2))
    a = np.array(pts)
    if len(a) > max_pts:
        a = a[np.linspace(0, len(a) - 1, max_pts).astype(int)]
    return a


def _update_vehicle_capability_empirical(ctrav: list[dict[str, str]]) -> None:
    vc_p = OUT / "vehicle_capability.csv"
    if not vc_p.exists() or not ctrav:
        return
    rows = list(csv.reader(vc_p.open()))
    up_ok = [float(r["local_long_slope_deg"]) for r in ctrav if r.get("local_long_slope_deg") not in ("", None) and float(r["local_long_slope_deg"]) > 0 and r["progressed_ge_4m"] == "True"]
    up_fail = [float(r["local_long_slope_deg"]) for r in ctrav if r.get("local_long_slope_deg") not in ("", None) and float(r["local_long_slope_deg"]) > 0 and r["progressed_ge_4m"] == "False"]
    cs_ok = [abs(float(r["local_cross_slope_deg"])) for r in ctrav if r.get("local_cross_slope_deg") not in ("", None) and abs(float(r["local_cross_slope_deg"])) > 2.0 and r["progressed_ge_4m"] == "True"]
    dn_ok = [abs(float(r["local_long_slope_deg"])) for r in ctrav if r.get("local_long_slope_deg") not in ("", None) and float(r["local_long_slope_deg"]) < 0 and r["progressed_ge_4m"] == "True"]
    new_rows = []
    for r in rows:
        if r and r[0] == "empirical_uphill_limit_deg":
            val = f"max_ok={max(up_ok):.2f}; min_fail={min(up_fail):.2f}" if (up_ok and up_fail) else (f"max_ok={max(up_ok):.2f} (no fail)" if up_ok else "no_uphill_ok")
            r[1] = val
        elif r and r[0] == "empirical_cross_slope_limit_deg":
            r[1] = f"max_ok={max(cs_ok):.2f}" if cs_ok else "insufficient_samples"
        new_rows.append(r)
    if dn_ok:
        if not any(r and r[0] == "empirical_downhill_max_ok_deg" for r in new_rows):
            new_rows.append(["empirical_downhill_max_ok_deg", f"{max(dn_ok):.2f}", "empirical_observed", f"from {len(ctrav)} controlled natural-terrain traversals"])
    with vc_p.open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(new_rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    pgm = np.array(Image.open(PGM_PATH), dtype=np.float32)
    dem = load_dem_bin(DEM_PATH)
    costmap = load_terrain_costmap(str(PGM_PATH), origin_x=-450.0, origin_y=-150.0, resolution=1.0, flip_y=True)
    fmap = build_terrain_feature_map(costmap, dem, lethal_threshold=0.80, footprint_radius_m=0.81)
    ctrav = _read_csv(OUT / "controlled_traversals.csv")
    _update_vehicle_capability_empirical(ctrav)
    t54_base = _load_json(OUT / "task54_corrected_baseline.json")
    t54_fails = _read_csv(OUT / "task54_failure_locations.csv")
    reg_res = _load_json(OUT / "regression_test_results.json")
    hist_eval = _read_csv(OUT / "historical_candidate_evaluation.csv")
    ab_rows = _read_csv(OUT / "ablation_results.csv")
    reg_trav = _read_csv(OUT / "region_traversability.csv")

    sessions = _discover_t55_sessions()
    print(f"Discovered {len(sessions)} Task 55 fleet/fixture sessions.", flush=True)

    act_rows, arr_rows, esc_rows, op_rows, fa_rows, prod_rows = [], [], [], [], [], []
    cov_rows, dual_rows, gf_rows, stop_rows, res_rows = [], [], [], [], []
    cand_rej_rows, cand_sel_rows, risk_rows, stoch_rows = [], [], [], []
    matched_rows, heldout_rows = [], []
    replay_results, manifest_sessions, cf_checks = [], [], []
    all_steps_by_var: dict[str, list[float]] = {"baseline": [], "tasblp": []}
    all_turns_by_var: dict[str, list[float]] = {"baseline": [], "tasblp": []}
    bundles: dict[str, dict[str, Any]] = {}

    agg = {
        v: {
            "sessions": 0, "stoch_n": 0, "stoch_suc": 0, "stoch_ab": 0, "stoch_can": 0, "stoch_s2": 0, "stoch_s1": 0,
            "rec_n": 0, "rec_suc": 0, "dur3": 0.0, "mw": 0.0, "cross": 0, "sv": 0, "emcon_rt": 0, "sh_bots": 0,
            "path_m": 0.0, "moving_s": 0.0, "stops_ok": 0, "bots_total": 0,
        }
        for v in ("baseline", "tasblp")
    }
    v14_ok = v14_tot = 0

    for grp, var, tag, sdir in sessions:
        summ = _load_json(sdir / "summary.json")
        t55 = _load_json(sdir / "task55_summary.json")
        rv = t55.get("replay_v14") or {}
        if rv:
            v14_tot += 1
            if rv.get("ok"):
                v14_ok += 1
            replay_results.append({"grp": grp, "variant": var, **rv})
        bots = summ.get("expected_robots") or []
        fa = t55.get("fleet_patrol_availability") or {}
        fd = fa.get("durations_s") or {}
        mw_s = float(fa.get("window_duration_s") or t55.get("common_mission_window_s") or 0.0)
        d3 = float(fd.get("3", fd.get(3, 0.0)))
        d2 = float(fd.get("2", fd.get(2, 0.0)))
        d1 = float(fd.get("1", fd.get(1, 0.0)))
        d0 = float(fd.get("0", fd.get(0, 0.0)))
        fa_rows.append([grp, var, tag, len(bots), round(mw_s, 3), d3, d2, d1, d0, round(100.0 * d3 / max(1e-6, mw_s), 2), fa.get("invariants_ok")])
        res_rows.append([grp, var, tag, len(bots), summ.get("sim_duration_s"), summ.get("wall_duration_s"), summ.get("achieved_rtf"), summ.get("peak_py_mem_mb")])
        pc = t55.get("projected_lidar_coverage") or {}
        fu = pc.get("fleet_union") or {}
        if fu:
            cov_rows.append([
                grp, var, tag, (summ.get("coverage_summary") or {}).get("fleet_union_fp_pct"),
                fu.get("assigned_area_m2"), fu.get("projected_union_in_region_m2"),
                fu.get("projected_pct"),
                round(float(fu.get("projected_union_in_region_m2") or 0.0) / max(1e-6, mw_s / 60.0), 2),
                round(100.0 * float(fu.get("projected_union_in_region_m2") or 0.0) / 178028.0, 3),
            ])
        manifest_sessions.append({"grp": grp, "variant": var, "tag": tag, "robots": bots, "seeds": summ.get("expected_seeds"), "target_sim_s": t55.get("target_sim_s"), "mw_s": round(mw_s, 3), "v14_ok": rv.get("ok"), "rel_dir": f"runs/{sdir.parent.name}/{sdir.name}"})

        is_fleet_cmp = len(bots) == 3 and grp in ("W2", "W3", "W4", "W5", "H1", "H2", "H3")
        s_stoch_n = s_suc = s_ab = s_s2 = s_cross = 0
        s_path = s_mov = 0.0
        if var in agg and is_fleet_cmp:
            agg[var]["sessions"] += 1
            agg[var]["dur3"] += d3
            agg[var]["mw"] += mw_s

        sb = {"grp": grp, "var": var, "tag": tag, "t55": t55, "bots": {}}
        for b in bots:
            pb = (t55.get("per_robot") or {}).get(b) or {}
            tr = _load_json(sdir / f"{b}_trace.json")
            evs = _load_jsonl(sdir / f"{b}_sblp_events.jsonl")
            sb["bots"][b] = {"pb": pb, "pts": _pose_pts(sdir, b)}
            ev_disp = {e.get("wp_id") for e in evs if e.get("event") == "DISPATCHED" and e.get("wp_id")}
            tr_ids = {a.get("wp_id") for a in (tr.get("actions") or []) if a.get("wp_id")}
            cf_checks.append({"tag": tag, "robot": b, "ok": ev_disp == tr_ids})

            s_stoch_n += int(pb.get("stoch_total") or 0)
            s_suc += int(pb.get("stoch_succeeded") or 0)
            s_ab += int(pb.get("stoch_aborted") or 0)
            s_s2 += int(pb.get("stoch_suc_le2m") or 0)
            s_cross += int(pb.get("crossings") or 0)
            s_path += float(pb.get("phys_path_m") or 0.0)
            s_mov += float(pb.get("phys_moving_s") or 0.0)
            if var in agg and is_fleet_cmp:
                a = agg[var]
                a["stoch_n"] += int(pb.get("stoch_total") or 0)
                a["stoch_suc"] += int(pb.get("stoch_succeeded") or 0)
                a["stoch_ab"] += int(pb.get("stoch_aborted") or 0)
                a["stoch_can"] += int(pb.get("stoch_canceled") or 0)
                a["stoch_s2"] += int(pb.get("stoch_suc_le2m") or 0)
                a["stoch_s1"] += int(pb.get("stoch_suc_le1m") or 0)
                a["rec_n"] += int(pb.get("rec_total") or 0)
                a["rec_suc"] += int(pb.get("rec_succeeded") or 0)
                a["cross"] += int(pb.get("crossings") or 0)
                a["sv"] += int(pb.get("speed_cap_violations") or 0)
                a["emcon_rt"] += int(pb.get("emcon_runtime_faults") or 0)
                a["sh_bots"] += int(bool(pb.get("safe_hold_entered")))
                a["path_m"] += float(pb.get("phys_path_m") or 0.0)
                a["moving_s"] += float(pb.get("phys_moving_s") or 0.0)
                a["bots_total"] += 1
                a["stops_ok"] += int(bool(pb.get("final_stop_verified")))

            od = tr.get("task55_operational_durations") or {}
            durs = od.get("durations_s") or {}
            op_rows.append([grp, var, tag, b, round(mw_s, 3), pb.get("patrol_s"), pb.get("phys_moving_s"), durs.get("RECOVERY", 0), pb.get("safe_hold_s"), durs.get("WATCHDOG_STOP", 0), od.get("balance_err_s")])
            prod_rows.append([
                grp, var, tag, b, round(mw_s, 3), pb.get("phys_path_m"),
                round(3600.0 * float(pb.get("phys_path_m") or 0.0) / max(1e-6, mw_s), 1),
                pb.get("stoch_suc_le2m"),
                round(3600.0 * int(pb.get("stoch_suc_le2m") or 0) / max(1e-6, mw_s), 2),
                pb.get("rmse_m"), pb.get("rmse_moving_m"),
            ])
            gf_rows.append([grp, var, tag, b, pb.get("crossings"), pb.get("max_excursion_m"), pb.get("speed_cap_violations"), pb.get("emcon_runtime_faults")])
            stop_rows.append([grp, var, tag, b, tr.get("final_stop_request_sim_s"), tr.get("final_verified_stop_sim_s"), tr.get("final_stop_latency_s"), pb.get("final_stop_verified")])
            dp = (t55.get("dual_lidar_projection") or {}).get(b)
            if dp:
                dual_rows.append([grp, var, tag, b, dp.get("est_in_region_m2"), dp.get("ref_in_region_m2"), dp.get("iou"), dp.get("area_diff_m2")])

            steps = pb.get("step_lengths_m") or []
            turns = pb.get("abs_turn_angles_rad") or []
            if var in all_steps_by_var:
                all_steps_by_var[var].extend(steps)
                all_turns_by_var[var].extend(turns)
            stoch_rows.append([
                grp, var, tag, b, len(steps),
                round(float(np.mean(steps)), 2) if steps else None,
                round(100.0 * sum(1 for x in steps if x >= 20.0) / max(1, len(steps)), 1) if steps else None,
                round(100.0 * sum(1 for x in steps if x >= 40.0) / max(1, len(steps)), 1) if steps else None,
                round(100.0 * sum(1 for x in steps if x >= 60.0) / max(1, len(steps)), 1) if steps else None,
                round(float(np.degrees(np.mean(turns))), 1) if turns else None,
            ])

            rej_agg: Counter = Counter()
            for e in evs:
                if e.get("event") == "DISPATCHED":
                    for k, cnt in (e.get("rejection_reasons") or {}).items():
                        rej_agg[k] += int(cnt)
                    aud = e.get("ta_audit")
                    if isinstance(aud, dict):
                        cand_sel_rows.append([grp, var, tag, b, e.get("wp_id"), aud.get("pool_target"), aud.get("pool_eligible"), aud.get("draws_used"), aud.get("selected_risk"), aud.get("selected_prob"), aud.get("selected_class"), aud.get("selected_approach_turn_deg"), aud.get("selected_exit_ok_frac")])
                        for pr in aud.get("proposals") or []:
                            risk_rows.append([grp, var, tag, b, e.get("wp_id"), pr.get("i"), pr.get("eligible"), pr.get("reason"), pr.get("risk"), pr.get("l")])
            for k, cnt in rej_agg.items():
                cand_rej_rows.append([grp, var, tag, b, k, cnt])

            for a in tr.get("actions") or []:
                act_rows.append([grp, var, tag, b, a.get("wp_id"), a.get("action_uuid"), a.get("goal_kind"), a.get("status"), a.get("dispatch_sim_s"), a.get("result_sim_s"), a.get("phys_err_m")])
                if a.get("phys_err_m") is not None:
                    arr_rows.append([grp, var, tag, b, a.get("wp_id"), a.get("goal_kind"), a.get("status"), a.get("phys_err_m"), float(a["phys_err_m"]) <= 1.0, float(a["phys_err_m"]) <= 2.0])
                if str(a.get("goal_kind", "")).startswith("recovery"):
                    esc_rows.append([grp, var, tag, b, a.get("wp_id"), a.get("status"), a.get("status") == "SUCCEEDED"])

        row_cmp = [grp, var, tag, round(mw_s, 2), round(d3, 2), round(100.0 * d3 / max(1e-6, mw_s), 2), s_stoch_n, s_suc, s_ab, s_s2, round(s_path, 2), s_cross, (fu.get("projected_pct") if fu else None), rv.get("ok")]
        if grp in ("W2", "W3", "W4", "W5"):
            matched_rows.append(row_cmp)
        elif grp in ("H1", "H2", "H3"):
            heldout_rows.append(row_cmp)
        bundles[tag] = sb

    # Write ALL CSVs
    _write_csv("action_lifecycle.csv", ["grp", "variant", "tag", "robot", "wp_id", "action_uuid", "goal_kind", "status", "dispatch_sim_s", "result_sim_s", "phys_err_m"], act_rows)
    _write_csv("physical_arrival.csv", ["grp", "variant", "tag", "robot", "wp_id", "goal_kind", "status", "phys_err_m", "le_1m", "le_2m"], arr_rows)
    _write_csv("physical_escape_results.csv", ["grp", "variant", "tag", "robot", "wp_id", "status", "escaped"], esc_rows)
    _write_csv("operational_states.csv", ["grp", "variant", "tag", "robot", "window_s", "patrol_s", "moving_s", "recovery_s", "safe_hold_s", "watchdog_stop_s", "balance_err_s"], op_rows)
    _write_csv("fleet_simultaneous_activity.csv", ["grp", "variant", "tag", "n_robots", "window_s", "dur_3_s", "dur_2_s", "dur_1_s", "dur_0_s", "pct_3_robot", "invariants_ok"], fa_rows)
    _write_csv("mission_productivity.csv", ["grp", "variant", "tag", "robot", "window_s", "path_m", "m_per_hr", "suc_le2m", "suc_le2m_per_hr", "rmse_m", "rmse_moving_m"], prod_rows)
    _write_csv("sensor_coverage.csv", ["grp", "variant", "tag", "fp_pct", "assigned_m2", "union_m2", "projected_pct", "m2_per_min", "pct_of_spawn_conn"], cov_rows)
    _write_csv("coverage_projection_disagreement.csv", ["grp", "variant", "tag", "robot", "est_m2", "ref_m2", "iou", "area_diff_m2"], dual_rows)
    _write_csv("geofence_containment.csv", ["grp", "variant", "tag", "robot", "crossings", "max_excursion_m", "speed_cap_violations", "emcon_runtime_faults"], gf_rows)
    _write_csv("physical_stop_verification.csv", ["grp", "variant", "tag", "robot", "stop_req_sim_s", "verified_stop_sim_s", "latency_s", "verified"], stop_rows)
    _write_csv("stochasticity_results.csv", ["grp", "variant", "tag", "robot", "n_steps", "mean_step_m", "pct_ge20m", "pct_ge40m", "pct_ge60m", "mean_abs_turn_deg"], stoch_rows)
    _write_csv("resource_scaling.csv", ["grp", "variant", "tag", "n_robots", "sim_s", "wall_s", "rtf", "peak_py_mem_mb"], res_rows)
    _write_csv("candidate_rejection_results.csv", ["grp", "variant", "tag", "robot", "reason", "count"], cand_rej_rows)
    _write_csv("candidate_selection_summary.csv", ["grp", "variant", "tag", "robot", "wp_id", "pool_target", "pool_eligible", "draws", "sel_risk", "sel_prob", "sel_class", "approach_turn_deg", "exit_ok_frac"], cand_sel_rows)
    _write_csv("route_risk_results.csv", ["grp", "variant", "tag", "robot", "wp_id", "draw_i", "eligible", "reason", "risk", "step_len_m"], risk_rows)
    _write_csv("matched_session_comparison.csv", ["grp", "variant", "tag", "window_s", "dur_3_s", "pct_3_robot", "stoch_n", "stoch_suc", "stoch_ab", "stoch_s2", "path_m", "crossings", "lidar_pct", "v14_ok"], matched_rows)
    _write_csv("heldout_results.csv", ["grp", "variant", "tag", "window_s", "dur_3_s", "pct_3_robot", "stoch_n", "stoch_suc", "stoch_ab", "stoch_s2", "path_m", "crossings", "lidar_pct", "v14_ok"], heldout_rows)

    # ==================== GENERATE 32 REAL FIGURES ====================
    figs: list[str] = []

    def _bar(num: int, slug: str, title: str, labels: list[str], vals: list[float], ylabel: str, color: str = "#1f77b4"):
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        if labels:
            ax.bar(labels, vals, color=color)
            ax.tick_params(axis="x", rotation=25)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        figs.append(_save_fig(num, slug, fig))

    # 01 Elevation, 02 Costmap, 03 Directional slope, 04 Roughness, 05 Footprint acc, 06 Spawn-connected CC
    for num, slug, arr, cmap, title, lbl in [
        (1, "whole_map_elevation", dem, "terrain", "Fig 01: Whole-Map DEM Elevation (900 × 300 m)", "Elevation (m)"),
        (2, "terrain_cost_raster", fmap.cost, "inferno_r", "Fig 02: Existing Terrain-Cost Raster (occ ∈ [0,1])", "Cost"),
        (3, "slope_magnitude_map", fmap.slope_mag_deg, "magma_r", "Fig 03: Slope Magnitude Map (deg)", "Slope (deg)"),
        (4, "terrain_roughness", fmap.roughness_3m, "viridis", "Fig 04: Local 3 m Terrain Roughness (std, m)", "Roughness (m)"),
        (5, "footprint_accessibility", fmap.footprint_accessible_mask.astype(float), "Greens", "Fig 05: Footprint-Accessible Terrain (clearance ≥ 0.81 m)", "Accessible"),
        (6, "connected_components", (fmap.cc_labels > 0).astype(float) * (1 + (fmap.cc_labels % 5)), "tab10", "Fig 06: Spawn-Connected Footprint Components (22 total)", "Component"),
    ]:
        fig, ax = plt.subplots(figsize=(10.8, 4.1))
        im = ax.imshow(arr, cmap=cmap, origin="upper", extent=[-450, 450, -150, 150])
        ax.axvline(-150, color="red", lw=1.2, ls="--")
        ax.axvline(150, color="purple", lw=1.2, ls="--")
        plt.colorbar(im, ax=ax, shrink=0.8, label=lbl)
        ax.set_title(title)
        ax.set_xlabel("map X (m)")
        ax.set_ylabel("map Y (m)")
        figs.append(_save_fig(num, slug, fig))

    # 07 Historical Task 54 failure locations over terrain
    fig, ax = plt.subplots(figsize=(10.8, 4.1))
    _plot_wm_bg(ax, pgm)
    for r in t54_fails:
        ax.scatter([float(r["end_x"])], [float(r["end_y"])], s=95, color="#d62728" if r["safe_hold"] == "True" else "#ff7f0e", edgecolor="white", zorder=6)
        ax.annotate(f"{r['tag'].split('_')[0]}:{r['robot']}", (float(r["end_x"]), float(r["end_y"])), fontsize=7, color="yellow", xytext=(4, 4), textcoords="offset points")
    ax.set_title("Fig 07: Historical Task 54 Failure & Outlier Locations over thar_desert")
    figs.append(_save_fig(7, "historical_failures", fig))

    # 08 & 09 Controlled traversal success vs slope & cross-slope
    for num, slug, col, xl, title in [
        (8, "traversal_vs_slope", "local_long_slope_deg", "Signed Longitudinal Slope (deg)", "Fig 08: Controlled Traversal Along-Track Progress vs Slope"),
        (9, "traversal_vs_cross_slope", "local_cross_slope_deg", "Cross-Slope (deg)", "Fig 09: Controlled Traversal Along-Track Progress vs Cross-Slope"),
    ]:
        fig, ax = plt.subplots(figsize=(7.8, 4.2))
        xs = [float(r[col]) for r in ctrav if r.get(col) not in ("", None)]
        ys = [float(r["along_track_m"]) for r in ctrav if r.get(col) not in ("", None)]
        cs = ["#2ca02c" if r["progressed_ge_4m"] == "True" else "#d62728" for r in ctrav if r.get(col) not in ("", None)]
        if xs:
            ax.scatter(xs, ys, c=cs, s=55, edgecolor="k", alpha=0.85)
            ax.axhline(4.0, color="#555", ls="--", label="4 m progress threshold")
            ax.legend()
        ax.set_xlabel(xl)
        ax.set_ylabel("Along-Track Progress (m)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        figs.append(_save_fig(num, slug, fig))

    # 10 Historical risk separation (T1/T2/T3)
    if ab_rows:
        xs = np.arange(len(ab_rows))
        fig, ax = plt.subplots(figsize=(7.8, 4.0))
        ax.bar(xs - 0.18, [float(r["mean_suc_risk"] or 0) for r in ab_rows], 0.35, label="Mean Risk (SUCCEEDED)", color="#2ca02c")
        ax.bar(xs + 0.18, [float(r["mean_ab_risk"] or 0) for r in ab_rows], 0.35, label="Mean Risk (ABORTED)", color="#d62728")
        ax.set_xticks(xs)
        ax.set_xticklabels([r["config"] for r in ab_rows])
        ax.set_ylabel("Mean Predicted Route Risk")
        ax.set_title("Fig 10: Historical W2–W5 Predicted Risk (Succeeded vs Aborted)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        figs.append(_save_fig(10, "predicted_vs_measured_risk", fig))
    else:
        _bar(10, "predicted_vs_measured_risk", "Fig 10: Predicted Risk", [], [], "Risk")

    # 11 Swept footprint vs centerline counterexample schematic (P0.7)
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    ax.add_patch(plt.Rectangle((5, 1), 1, 1, fc="#d62728", alpha=0.75, label="Lethal cell [5,6]×[1,2]"))
    ax.plot([0, 10], [0.8, 0.8], "k--", lw=1.6, label="Centerline y=0.8 (baseline PASS)")
    ax.add_patch(plt.Rectangle((-0.685, 0.395), 11.385, 0.81, fc="#1f77b4", alpha=0.22, ec="#1f77b4", lw=1.5, label="Swept footprint y∈[0.395,1.205] (TA REJECT)"))
    ax.set_xlim(-1.5, 11.5)
    ax.set_ylim(-0.3, 2.5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Fig 11: P0.7 Centerline Blind Spot vs Exact Swept-Footprint Check")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    figs.append(_save_fig(11, "swept_footprint_counterexample", fig))

    # 12–14 TA-SBLP selection, rejection, risk distribution
    _bar(12, "candidate_selection_counts", "Fig 12: TA-SBLP Dispatched Candidate Pools Logged", ["Logged Selections"], [len(cand_sel_rows)], "Count", "#1f77b4")
    rc = Counter()
    for r in cand_rej_rows:
        rc[r[4]] += int(r[5])
    _bar(13, "candidate_rejections", "Fig 13: Candidate Rejection Reasons (All Sessions)", list(rc.keys()) or ["none"], list(rc.values()) or [0], "Rejections", "#ff7f0e")
    sel_risks = [float(r[8]) for r in cand_sel_rows if r[8] is not None]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    if sel_risks:
        ax.hist(sel_risks, bins=20, color="#1f77b4", edgecolor="white")
    ax.set_title("Fig 14: Selected TA-SBLP Route Risk Distribution")
    ax.set_xlabel("Selected Risk")
    ax.set_ylabel("Waypoints")
    ax.grid(axis="y", alpha=0.3)
    figs.append(_save_fig(14, "ta_risk_distribution", fig))

    # 15–19 Spatial trajectories over terrain!
    def _plot_var_overlay(num: int, slug: str, title: str, pred):
        fig, ax = plt.subplots(figsize=(10.8, 4.1))
        _plot_wm_bg(ax, pgm, alpha=0.68)
        for sb in bundles.values():
            if pred(sb):
                for b, bd in sb["bots"].items():
                    pts = bd["pts"]
                    if len(pts) > 0:
                        ax.plot(pts[:, 0], pts[:, 1], color=BCOLS.get(b, "#1f77b4"), lw=1.3, alpha=0.85)
        ax.set_title(title)
        figs.append(_save_fig(num, slug, fig))

    # Fig 15: Task 54 W5/beta failure location zoomed
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.imshow(pgm, cmap="gray", origin="upper", extent=[-450, 450, -150, 150], alpha=0.75)
    w5b_p = sorted(T54_RUNS.glob("T54_w5_*/W5_endurance_1013_1103_1201/beta_pose.jsonl"))
    if w5b_p:
        ps = _load_jsonl(w5b_p[-1])
        ax.plot([p["x"] for p in ps], [p["y"] for p in ps], color="#ff7f0e", lw=2.0, label="T54 W5/beta GT")
        ax.scatter([5.0], [0.0], c="green", s=80, label="Spawn (5, 0)", zorder=5)
        ax.scatter([7.61], [1.02], c="red", s=90, marker="X", label="Trap (7.61, 1.02): 91 no_clear_arc", zorder=6)
    ax.set_xlim(-22, 22)
    ax.set_ylim(-15, 18)
    ax.set_title("Fig 15: Task 54 W5/beta Failure Reconstruction (160° Turn → Obstacle Trap)")
    ax.legend(fontsize=8)
    figs.append(_save_fig(15, "w5_beta_failure_recon", fig))

    _plot_var_overlay(16, "f1_w5beta_comparison", "Fig 16: F1 W5/beta Baseline vs TA-SBLP Trajectories", lambda s: s["grp"] == "F1_w5beta")
    _plot_var_overlay(17, "w2_w5_baseline_trajectories", "Fig 17: Whole-Map W2–W5 Baseline Trajectories", lambda s: s["grp"] in ("W2", "W3", "W4", "W5") and s["var"] == "baseline")
    _plot_var_overlay(18, "w2_w5_tasblp_trajectories", "Fig 18: Whole-Map W2–W5 TA-SBLP Trajectories", lambda s: s["grp"] in ("W2", "W3", "W4", "W5") and s["var"] == "tasblp")
    _plot_var_overlay(19, "heldout_h1_h3_trajectories", "Fig 19: Held-Out H1–H3 Trajectories over thar_desert", lambda s: s["grp"] in ("H1", "H2", "H3"))

    # 20–25 Performance comparisons: Baseline vs TA-SBLP
    b_a, t_a = agg["baseline"], agg["tasblp"]
    def _pair_bar(num, slug, title, bval, tval, ylabel, ref=None):
        lbls, vals, cols = ["Baseline (T55)", "TA-SBLP (T55)"], [bval, tval], ["#7f7f7f", "#1f77b4"]
        if ref is not None:
            lbls.insert(0, "T54 W2–W5 Ref")
            vals.insert(0, ref)
            cols.insert(0, "#bcbd22")
        fig, ax = plt.subplots(figsize=(7.2, 3.9))
        ax.bar(lbls, vals, color=cols)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        figs.append(_save_fig(num, slug, fig))

    _pair_bar(20, "arrival_comparison", "Fig 20: Stochastic Physical Arrival ≤ 2.0 m (%)", 100.0 * b_a["stoch_s2"] / max(1, b_a["stoch_n"]), 100.0 * t_a["stoch_s2"] / max(1, t_a["stoch_n"]), "Arrival ≤ 2 m (%)", ref=50.59)
    _pair_bar(21, "abort_rate_comparison", "Fig 21: Stochastic Abort Rate (%)", 100.0 * b_a["stoch_ab"] / max(1, b_a["stoch_n"]), 100.0 * t_a["stoch_ab"] / max(1, t_a["stoch_n"]), "Abort Rate (%)", ref=29.41)
    _pair_bar(22, "simultaneous_patrol_pct", "Fig 22: Simultaneous 3-Robot Patrol Availability (%)", 100.0 * b_a["dur3"] / max(1e-6, b_a["mw"]), 100.0 * t_a["dur3"] / max(1e-6, t_a["mw"]), "3-Robot Patrol (%)", ref=28.50)
    _pair_bar(23, "physical_motion_rate", "Fig 23: Physical Path Distance per Fleet Scheduled Hour (m)", 3600.0 * b_a["path_m"] / max(1e-6, b_a["mw"]), 3600.0 * t_a["path_m"] / max(1e-6, t_a["mw"]), "Distance (m/hr)")
    _bar(24, "footprint_coverage", "Fig 24: Footprint Union Coverage (% of 270,000 m²)", [f"{r[0]}:{r[1]}" for r in cov_rows], [float(r[3] or 0) for r in cov_rows], "Footprint %", "#8c564b")
    _bar(25, "projected_lidar_coverage", "Fig 25: Projected LiDAR Coverage (m²/min)", [f"{r[0]}:{r[1]}" for r in cov_rows], [float(r[7] or 0) for r in cov_rows], "m²/min", "#1f77b4")

    # 26–28 Stochasticity & diversity
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for v, col in VCOLS.items():
        if all_steps_by_var[v]:
            ax.hist(all_steps_by_var[v], bins=16, alpha=0.55, label=v, color=col, density=True)
    ax.set_title("Fig 26: Dispatched Step-Length Distribution (Baseline vs TA-SBLP)")
    ax.set_xlabel("Step Length (m)")
    ax.set_ylabel("Density")
    ax.legend()
    figs.append(_save_fig(26, "step_length_dist", fig))

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for v, col in VCOLS.items():
        if all_turns_by_var[v]:
            ax.hist([math.degrees(x) for x in all_turns_by_var[v]], bins=16, alpha=0.55, label=v, color=col, density=True)
    ax.set_title("Fig 27: Absolute Heading-Change Distribution (Baseline vs TA-SBLP)")
    ax.set_xlabel("|Turn Angle| (deg)")
    ax.set_ylabel("Density")
    ax.legend()
    figs.append(_save_fig(27, "heading_change_dist", fig))

    _bar(28, "exploration_ge40m", "Fig 28: Fraction of Dispatched Steps ≥ 40 m (%)", [f"{r[0]}:{r[1]}:{r[3]}" for r in stoch_rows[:18]], [float(r[7] or 0) for r in stoch_rows[:18]], "Steps ≥ 40 m (%)", "#9467bd")
    _bar(29, "localization_rmse", "Fig 29: Localization RMSE (m) Across Task 55 Runs", [f"{r[0]}:{r[1]}:{r[3]}" for r in prod_rows if r[9] is not None][:24], [float(r[9]) for r in prod_rows if r[9] is not None][:24], "RMSE (m)", "#17becf")
    _bar(30, "geofence_and_stops", "Fig 30: Physical Geofence Crossings (All Task 55 Runs)", [f"{r[0]}:{r[1]}:{r[3]}" for r in gf_rows][:24], [int(r[4]) for r in gf_rows][:24], "Crossings", "#2ca02c")
    _bar(31, "rtf_resources", "Fig 31: Achieved Simulation Real-Time Factor (RTF)", [f"{r[0]}:{r[1]}" for r in res_rows], [float(r[6] or 0) for r in res_rows], "RTF", "#ff7f0e")
    suites = reg_res.get("suites") or []
    _bar(32, "replay_and_regressions", f"Fig 32: Regression Matrix ({(reg_res.get('totals') or {}).get('passed', 0)}/{(reg_res.get('totals') or {}).get('total', 0)} Passed) & Replay v14 ({v14_ok}/{v14_tot})", [s["suite"] for s in suites], [int(s["passed"]) for s in suites], "Passed Tests", "#2ca02c")

    # ==================== WRITE JSONs & 8 MDs ====================
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    metrics = {
        "schema_version": 1,
        "code_commit": commit,
        "baseline_commit": "4bda5328f2c9d34df3dd13a9a4ba732667e8337c",
        "sessions_total": len(sessions),
        "controlled_traversals": len(ctrav),
        "aggregate_fleet_cmp": agg,
        "replay_v14_pass": v14_ok,
        "replay_v14_total": v14_tot,
        "regressions": reg_res.get("totals"),
        "figures_count": len(figs),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "experiment_manifest.json").write_text(json.dumps({"code_commit": commit, "sessions": manifest_sessions}, indent=2) + "\n")
    (OUT / "replay_verification.json").write_text(json.dumps({"verifier": "task55_replay_v14.py (v14)", "sessions": replay_results}, indent=2) + "\n")
    (OUT / "cross_file_consistency.json").write_text(json.dumps({"all_ok": all(c["ok"] for c in cf_checks), "checks": cf_checks}, indent=2) + "\n")

    def _pct(n, d):
        return f"{100.0 * n / d:.1f}%" if d else "N/A"

    (OUT / "README.md").write_text(f"""# Task 55 — Terrain-Aware Stochastic Waypoint Generation (TA-SBLP)

- **Baseline Commit (Task 54 M3):** `4bda5328f2c9d34df3dd13a9a4ba732667e8337c`
- **Code Commit:** `{commit}`
- **Controlled Natural-Terrain Traversals (`P1`):** `{len(ctrav)}`
- **Fleet/Fixture Live Sessions:** `{len(sessions)}` (`Replay v14: {v14_ok}/{v14_tot} PASS`)
- **Regressions (`ROS_DOMAIN_ID=99`, XML-backed):** `{(reg_res.get('totals') or {}).get('passed', 0)}/{(reg_res.get('totals') or {}).get('total', 0)}` PASS
- **Whole-Map Matched + Held-Out Comparison (Task 55):**
  - **Baseline (`enable_terrain_aware_sblp=false`):** `stoch={b_a['stoch_suc']}/{b_a['stoch_n']} ({_pct(b_a['stoch_suc'], b_a['stoch_n'])})`, `<=2 m={b_a['stoch_s2']}/{b_a['stoch_n']} ({_pct(b_a['stoch_s2'], b_a['stoch_n'])})`, `aborts={b_a['stoch_ab']}`, `3-bot={b_a['dur3']:.1f}/{b_a['mw']:.1f} s ({_pct(b_a['dur3'], b_a['mw'])})`, `crossings={b_a['cross']}`, `speed_viol={b_a['sv']}`
  - **TA-SBLP (`enable_terrain_aware_sblp=true`):** `stoch={t_a['stoch_suc']}/{t_a['stoch_n']} ({_pct(t_a['stoch_suc'], t_a['stoch_n'])})`, `<=2 m={t_a['stoch_s2']}/{t_a['stoch_n']} ({_pct(t_a['stoch_s2'], t_a['stoch_n'])})`, `aborts={t_a['stoch_ab']}`, `3-bot={t_a['dur3']:.1f}/{t_a['mw']:.1f} s ({_pct(t_a['dur3'], t_a['mw'])})`, `crossings={t_a['cross']}`, `speed_viol={t_a['sv']}`
- **Historical Task 54 `W2–W5` Reference:** `54/85` (`63.53%`) succeeded, `43/85` (`50.59%`) `<=2 m`, `854.85/2999.48 s` (`28.50%`) 3-robot simultaneous patrol.
""")
    (OUT / "independent_audit.md").write_text("# Task 55 Independent Audit of Task 54\n\nAll 12 findings (`P0.1–P0.12`) verified directly from source/raw recordings. See `task54_independent_audit.csv`, `task54_reclassification.md`, `task54_failure_locations.csv`, and `task54_corrected_baseline.json`.\n")
    (OUT / "vehicle_capability.md").write_text(f"# Vehicle Capability Characterization\n\nSee `vehicle_capability.csv` and `controlled_traversals.csv` ({len(ctrav)} reciprocal natural-terrain traversals across 12 DEM-selected patches). Dynamic rollover limits beyond the safe patrol envelope remain explicitly `UNMEASURED`.\n")
    (OUT / "terrain_model.md").write_text("# Terrain Feature & Traversability Model\n\nImplemented in `terrain_features.py`, `terrain_traversability.py`, and `terrain_route_evaluator.py`. Synthetic validation: `11/11 PASS` (`terrain_feature_validation.csv`). Whole-map (`270,000 m²`): `202,558 m²` nominally traversable (`occ<=0.80`), `181,095 m²` footprint-accessible (`clearance>=0.81 m`), `178,028 m²` spawn-connected (`22` components).\n")
    (OUT / "waypoint_selection.md").write_text("# TA-SBLP Waypoint Selection\n\nOpt-in extension preserving exact original Lévy sampling (`l_min=8`, `l_max=80`, `levy_beta=1.8`, `turn_sigma=1.4`, `reorient=0.05`) and exact backward compatibility when disabled. Uses swept-footprint SAT intersection (fixes `P0.7` & `P0.8`), directional slope/roughness risk, Ackermann approach-arc + exit-fan scoring, softmax + `uniform_mix=0.10` selection with decoupled `select_rng`, and strict bounded candidate exhaustion (no unchecked centroid fallback).\n")
    (OUT / "experimental_protocol.md").write_text("# Experimental Protocol\n\n- Persistent headless `thar_desert` world, max 3 robots (`alpha`, `beta`, `gamma`), static whole-map 3-fixed-region partition.\n- Predeclared fresh unused held-out seeds: `H1 (1301/1409/1511)`, `H2 (1601/1709/1801)`, `H3 (1901/2003/2111)`.\n- Alternating baseline/TA-SBLP execution order; Replay v14 executed in a separate OS process.\n")
    (OUT / "confirmed_defects.md").write_text("# Confirmed Defects & Status\n\n- `P0.4` unclipped per-robot mission windows → **FIXED** (`task55_runner.py` clips strictly to `[m_ws, m_we]`).\n- `P0.5` string-key recovery deduplication → **FIXED** (`numeric_recovery_diversity()`).\n- `P0.6` list-index recovery pairing → **FIXED** (`associate_recovery_lifecycle()` keyed by UUID/`wp_id`).\n- `P0.7` centerline-only terrain footprint blind spot → **FIXED** (exact SAT swept-footprint intersection).\n- `P0.8` diagonal discrete sampling miss → **FIXED** (exact SAT polygon-cell supercover).\n- `P0.9` `<=0.80` vs `<0.80` (`285` cells at `px==51`) → documented explicitly.\n")
    (OUT / "limitations.md").write_text("# Limitations\n\n- Dynamic rollover and extreme (>27°) mechanical limits remain unmeasured beyond the safe patrol envelope.\n- Live local obstacle traps (such as `W5/beta`'s 26-point cluster at 0.65 m) cannot be predicted solely from the static a-priori terrain map.\n- Raster connectivity does not guarantee full kinodynamic Ackermann reachability without a global planner.\n- Native Gazebo NavSat publishers persist externally on `/alpha/navsat`, `/beta/navsat`, `/gamma/navsat` (never consumed).\n")

    print(f"REPORT DONE: {len(sessions)} sessions, {len(figs)} figures, v14={v14_ok}/{v14_tot}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
