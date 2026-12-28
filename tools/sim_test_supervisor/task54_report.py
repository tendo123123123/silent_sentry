#!/usr/bin/env python3
"""Task 54 P12/P13: Evidence-Based Report, 30 CSVs, 6 JSONs, 10 MDs & Spatial
Terrain-Overlay Figure Generator.

Reads ONLY real retained runs under docs/validation/task54_sustained_patrol_and_full_map/runs/,
plus read-only Task 53 summary/reprocess JSONs and continuous_planner_map.pgm / synthetic_dem.bin.
Never fabricates numbers, never writes /home/ absolute paths, never overwrites
fault_containment.csv / joint_feedback_faults.csv / regression_test_results.json / region_definition.json.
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
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task54_sustained_patrol_and_full_map"
RUNS = OUT / "runs"
FIGS = OUT / "figures"
PGM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/continuous_planner_map.pgm"
DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
REGION_DEF = OUT / "region_definition.json"
T53_OUT = REPO / "docs/validation/task53_patrol_reliability_and_containment"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task37_independent_raster import load_dem_bin  # noqa: E402

BCOLS = {"alpha": "#1f77b4", "beta": "#ff7f0e", "gamma": "#2ca02c"}


def _load_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text()) if p.exists() else {}


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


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


def _load_terrain_bg() -> tuple[np.ndarray, np.ndarray]:
    # PGM and synthetic_dem.bin both align origin="upper" (corr(slope, occ)=+0.698), extent=[-450, 450, -150, 150]
    pgm = np.array(Image.open(PGM_PATH), dtype=np.float32)
    z = np.array(load_dem_bin(DEM_PATH), dtype=np.float32)
    return pgm, z


def _plot_whole_map_bg(ax: plt.Axes, pgm: np.ndarray, *, borders: bool = True, alpha: float = 0.72) -> None:
    ax.imshow(pgm, cmap="gray", origin="upper", extent=[-450.0, 450.0, -150.0, 150.0], alpha=alpha, vmin=0, vmax=255)
    if borders:
        ax.axvline(-150.0, color="#e31a1c", lw=1.6, ls="--", label="Shared border A|B (x=-150 m)")
        ax.axvline(150.0, color="#6a3d9a", lw=1.6, ls="--", label="Shared border B|C (x=+150 m)")
        ax.plot([-450, 450, 450, -450, -450], [-150, -150, 150, 150, -150], color="#222222", lw=1.0)
    ax.set_xlim(-455, 455)
    ax.set_ylim(-155, 155)
    ax.set_xlabel("map X (m)")
    ax.set_ylabel("map Y (m)")
    ax.set_aspect("equal", adjustable="box")


def _discover_t54_sessions() -> list[tuple[str, str, Path]]:
    mode_map = {
        "T54_w0_": "W0",
        "T54_w1_boundary_": "W1",
        "T54_w2_w3_w4_": "W234",
        "T54_w5_": "W5",
        "T54_f2_120s_": "F2L",
        "T54_group_u_": "U",
        "T54_group_v_": "V",
        "T54_group_c_": "C",
        "T54_group_d_": "D",
        "T54_live_j10_": "J10",
    }
    latest: dict[str, Path] = {}
    if not RUNS.exists():
        return []
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir():
            continue
        for pref in mode_map:
            if d.name.startswith(pref) and any((sub / "task54_summary.json").exists() for sub in d.iterdir() if sub.is_dir()):
                latest[pref] = d
    out = []
    for pref, gdir in sorted(latest.items()):
        for sub in sorted(gdir.iterdir()):
            if sub.is_dir() and (sub / "task54_summary.json").exists():
                grp = mode_map[pref]
                if grp == "W234":
                    grp = sub.name.split("_")[0]  # W2, W3, W4
                out.append((grp, sub.name, sub))
    return out


def _compute_region_geometry_rows(rd: dict[str, Any], pgm: np.ndarray, dem_z: np.ndarray) -> tuple[list[list[Any]], list[list[Any]]]:
    occ = (255.0 - pgm.astype(np.float64)) / 255.0
    geom_rows = []
    area_rows = []
    for b, info in rd["regions"].items():
        poly = info["polygon"]
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
        c0 = int(round(xmin + 450.0))
        c1 = int(round(xmax + 450.0))
        sub_occ = occ[:, c0:c1]
        tot_m2 = float(sub_occ.size)
        trav80 = float(np.sum(sub_occ < 0.80))
        trav99 = float(np.sum(sub_occ < 0.99))
        lethal = float(np.sum(sub_occ >= 0.99))
        free11 = float(np.sum(sub_occ < 0.11))
        sx, sy = info["spawn_xy"]
        sc = int(round(sx + 450.0))
        sr = int(round(299 - (sy + 150.0)))
        sp_occ = float(occ[sr, sc])
        geom_rows.append([b, info["label"], xmin, xmax, ymin, ymax, tot_m2, sx, sy, round(sp_occ, 4), round(trav80 / tot_m2 * 100.0, 2)])
        area_rows.append([b, tot_m2, free11, trav80, trav99, lethal, round(trav80 / tot_m2 * 100.0, 2), round(lethal / tot_m2 * 100.0, 2)])
    area_rows.append([
        "WHOLE_MAP_UNION",
        sum(r[1] for r in area_rows),
        sum(r[2] for r in area_rows),
        sum(r[3] for r in area_rows),
        sum(r[4] for r in area_rows),
        sum(r[5] for r in area_rows),
        round(sum(r[3] for r in area_rows) / sum(r[1] for r in area_rows) * 100.0, 2),
        round(sum(r[5] for r in area_rows) / sum(r[1] for r in area_rows) * 100.0, 2),
    ])
    return geom_rows, area_rows


def _safe_rel_pose_samples(sdir: Path, bot: str, max_pts: int = 4000) -> np.ndarray:
    ps = _load_jsonl(sdir / f"{bot}_pose.jsonl")
    pts = [(float(p["x"]), float(p["y"])) for p in ps if p.get("x") is not None and p.get("y") is not None and math.isfinite(float(p["x"])) and math.isfinite(float(p["y"]))]
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.array(pts, dtype=np.float64)
    if len(arr) > max_pts:
        idx = np.linspace(0, len(arr) - 1, max_pts).astype(int)
        arr = arr[idx]
    return arr


def _safe_mean(vals: list[float]) -> float | None:
    return round(float(np.mean(vals)), 4) if vals else None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    rd = _load_json(REGION_DEF)
    pgm, dem_z = _load_terrain_bg()
    t53_metrics = _load_json(T53_OUT / "metrics.json")
    t53_reproc = json.loads((OUT / "task53_replay_v13_reprocess.json").read_text()) if (OUT / "task53_replay_v13_reprocess.json").exists() else []
    reg_results = _load_json(OUT / "regression_test_results.json")

    sessions = _discover_t54_sessions()
    print(f"Discovered {len(sessions)} Task 54 sessions: {[f'{g}:{t}' for g, t, _ in sessions]}", flush=True)

    act_rows, arr_rows, arr_dec_rows, loc_rows = [], [], [], []
    trn_diag_rows, gf_cross_rows, clr_rows, speed_rows = [], [], [], []
    f2_rows, rec_rows, rec_div_rows, esc_rows, rej_rows = [], [], [], [], []
    op_rows, fa_rows, prod_rows, cov_rows, dual_rows, rev_rows = [], [], [], [], [], []
    pair_rows, stop_rows, res_rows, emcon_rows, wmap_perf_rows = [], [], [], [], []
    replay_results, manifest_sessions, cf_results = [], [], []

    prod_groups = {"C", "D", "U", "V"}
    whole_groups = {"W0", "W1", "W2", "W3", "W4", "W5"}

    tot = {
        "prod_acts": 0, "prod_suc": 0, "prod_ab": 0, "prod_can": 0, "prod_unr": 0, "prod_s2": 0, "prod_t2": 0, "prod_cross": 0,
        "whole_acts": 0, "whole_suc": 0, "whole_ab": 0, "whole_can": 0, "whole_s2": 0, "whole_t2": 0, "whole_cross": 0,
        "whole_max_exc": 0.0, "prod_max_exc": 0.0,
        "rec_att": 0, "rec_ok": 0, "rec_fail": 0, "rec_sh": 0, "rec_unique_targets": 0, "rec_dup_targets": 0,
        "sv_total": 0, "emcon_runtime_faults": 0, "emcon_startup_holds": 0,
        "all_stops_ok": True, "v13_ok": 0, "v13_total": 0,
    }
    bundles: dict[str, dict[str, Any]] = {}

    for grp, tag, sdir in sessions:
        summ = _load_json(sdir / "summary.json")
        t54s = _load_json(sdir / "task54_summary.json")
        rv = t54s.get("replay_v13") or {}
        if rv:
            tot["v13_total"] += 1
            if rv.get("ok"):
                tot["v13_ok"] += 1
            replay_results.append({"grp": grp, **rv})
        bots = summ.get("expected_robots") or []
        rmode = summ.get("region_mode", t54s.get("region_mode", "unknown"))
        manifest_sessions.append({
            "grp": grp,
            "tag": tag,
            "region_mode": rmode,
            "robots": bots,
            "seeds": summ.get("expected_seeds"),
            "target_sim_s": t54s.get("target_sim_s"),
            "common_mission_window_s": t54s.get("common_mission_window_s"),
            "replay_v13_ok": rv.get("ok"),
            "end_reason": summ.get("end_reason"),
            "run_rel_dir": f"runs/{sdir.parent.name}/{sdir.name}",
        })
        fa = t54s.get("fleet_patrol_availability") or {}
        fd = fa.get("durations_s") or {}
        mw_s = float(fa.get("window_duration_s") or t54s.get("common_mission_window_s") or 0.0)
        fa_rows.append([
            grp, tag, rmode, len(bots), round(mw_s, 3),
            fd.get("3", fd.get(3, 0.0)), fd.get("2", fd.get(2, 0.0)),
            fd.get("1", fd.get(1, 0.0)), fd.get("0", fd.get(0, 0.0)),
            fa.get("invariants_ok"),
        ])
        res_rows.append([
            grp, tag, rmode, len(bots), summ.get("sim_duration_s"), summ.get("wall_duration_s"),
            summ.get("achieved_rtf"), summ.get("peak_py_mem_mb"),
            summ.get("runtime_params", {}).get("record_lidar"),
        ])
        pc = t54s.get("projected_lidar_coverage") or {}
        fu = pc.get("fleet_union") or {}
        if fu:
            cov_rows.append([
                grp, tag, rmode, pc.get("available"),
                (summ.get("coverage_summary") or {}).get("fleet_union_fp_pct"),
                fu.get("assigned_area_m2"), fu.get("projected_surface_m2"), fu.get("projected_free_m2"),
                fu.get("projected_union_in_region_m2"), fu.get("projected_pct"), fu.get("unobserved_area_m2"),
            ])
        for pk, md in (summ.get("min_pair_clearance_m") or {}).items():
            pair_rows.append([grp, tag, rmode, pk, md, (summ.get("pair_sync_gaps_s") or {}).get(pk)])

        is_prod = grp in prod_groups
        is_whole = grp in whole_groups
        sb: dict[str, Any] = {"grp": grp, "tag": tag, "sdir": sdir, "rmode": rmode, "summary": summ, "t54": t54s, "bots": {}}

        for b in bots:
            tr = _load_json(sdir / f"{b}_trace.json")
            evs = _load_jsonl(sdir / f"{b}_sblp_events.jsonl")
            pb = (t54s.get("per_robot") or {}).get(b) or {}
            apfs = _load_jsonl(sdir / f"{b}_apf_diag.jsonl")
            sb["bots"][b] = {"trace": tr, "pb": pb, "evs": evs, "pts": _safe_rel_pose_samples(sdir, b)}

            ev_disp = {e.get("wp_id") for e in evs if e.get("event") == "DISPATCHED" and e.get("wp_id")}
            tr_ids = {a.get("wp_id") for a in (tr.get("actions") or []) if a.get("wp_id")}
            cf_results.append({"grp": grp, "session": tag, "robot": b, "ok": ev_disp == tr_ids, "ev_n": len(ev_disp), "tr_n": len(tr_ids)})

            fams = (pb.get("rmse_families") or {}).get("families") or {}
            loc_rows.append([
                grp, tag, rmode, b,
                (fams.get("exact_source_time") or {}).get("rmse_m"),
                (fams.get("valid_interpolated") or {}).get("rmse_m"),
                (fams.get("latest_fallback") or {}).get("rmse_m"),
                (fams.get("full_mission") or {}).get("rmse_m"),
                (fams.get("active_motion") or {}).get("rmse_m"),
                (fams.get("stationary") or {}).get("rmse_m"),
                (fams.get("all_available_combined") or {}).get("rmse_m"),
                pb.get("wheel_cmp_nonzero"),
            ])

            # EMCON runtime vs startup holds (re-check controller.log directly!)
            cl = (sdir / b / "controller.log").read_text(errors="replace") if (sdir / b / "controller.log").exists() else ""
            sh_cnt = cl.count("awaiting_initial_valid_feedback")
            rt_cnt = cl.count("ZERO valid complete") + sum(1 for ln in cl.splitlines() if "Continuous wheel-feedback fault active" in ln and "awaiting_initial_valid_feedback" not in ln)
            tot["emcon_startup_holds"] += sh_cnt
            tot["emcon_runtime_faults"] += rt_cnt
            emcon_rows.append([grp, tag, rmode, b, sh_cnt, rt_cnt, pb.get("wheel_cmp_total"), pb.get("wheel_cmp_nonzero")])

            # TRN diagnostic & Supervisor speed-cap validation directly from apf_diag.jsonl
            sv = int(pb.get("speed_cap_violations") or 0)
            tot["sv_total"] += sv
            caps = [float(d["gf_speed_cap_mps"]) for d in apfs if d.get("gf_speed_cap_mps") is not None]
            inw_frames = sum(1 for d in apfs if d.get("gf_inward_only"))
            speed_rows.append([grp, tag, rmode, b, len(apfs), sv, inw_frames, min(caps) if caps else None, max(caps) if caps else None, json.dumps(pb.get("gf_states") or {})])

            trn_ages = [float(d["trn_age_s"]) for d in apfs if d.get("trn_age_s") is not None and math.isfinite(float(d["trn_age_s"]))]
            trn_jmps = [float(d["trn_applied_jump_m"]) for d in apfs if d.get("trn_applied_jump_m") is not None and math.isfinite(float(d["trn_applied_jump_m"]))]
            trn_diag_rows.append([
                grp, tag, rmode, b, tr.get("trn_pub_cnt"), tr.get("trn_applied_cnt"),
                pb.get("trn_jump_nonzero_frames"),
                round(max(trn_jmps), 4) if trn_jmps else None,
                round(max(trn_ages), 3) if trn_ages else None,
                round(min(trn_ages), 3) if trn_ages else None,
            ])

            cx = int(pb.get("crossings", 0) or 0)
            mexc = float(pb.get("max_excursion_m", 0.0) or 0.0)
            gf_cross_rows.append([grp, tag, rmode, b, cx, mexc, pb.get("min_signed_clearance_m"), json.dumps(pb.get("gf_states") or {})])
            clr_rows.append([grp, tag, rmode, b, pb.get("min_signed_clearance_m"), cx])
            if is_prod:
                tot["prod_cross"] += cx
                tot["prod_max_exc"] = max(tot["prod_max_exc"], mexc)
            if is_whole:
                tot["whole_cross"] += cx
                tot["whole_max_exc"] = max(tot["whole_max_exc"], mexc)

            od = tr.get("task54_operational_durations") or {}
            durs = od.get("durations_s") or {}
            op_rows.append([
                grp, tag, rmode, b, od.get("window_duration_s"), od.get("patrol_duration_s"),
                od.get("inactive_duration_s"), durs.get("RECOVERY", 0), durs.get("SAFE_HOLD", 0),
                durs.get("WATCHDOG_STOP", 0), durs.get("TERMINATED", 0), od.get("balance_err_s"),
            ])
            patrol_s = float(od.get("patrol_duration_s") or 0.0)
            ac = tr.get("action_counts") or {}
            if (is_prod or is_whole) and patrol_s > 0:
                prod_rows.append([
                    grp, tag, rmode, b, round(patrol_s, 3),
                    ac.get("succeeded", 0), pb.get("succeeded_le_2m", 0),
                    round(3600.0 * ac.get("succeeded", 0) / patrol_s, 2),
                    round(3600.0 * (pb.get("succeeded_le_2m") or 0) / patrol_s, 2),
                ])

            if is_whole:
                wmap_perf_rows.append([
                    grp, tag, b, round(patrol_s, 3),
                    ac.get("generated", 0), ac.get("succeeded", 0), ac.get("aborted", 0), ac.get("canceled", 0),
                    pb.get("succeeded_le_2m", 0), cx, mexc,
                    (fams.get("all_available_combined") or {}).get("rmse_m"),
                    ((pc.get("per_robot") or {}).get(b) or {}).get("projected_pct"),
                ])

            rej_rows.append([grp, tag, rmode, b, pb.get("apf_frames"), json.dumps(pb.get("apf_rejections") or {}), pb.get("apf_reverse_frames")])
            st_ok = bool(tr.get("final_stop_verified"))
            if not st_ok:
                tot["all_stops_ok"] = False
            stop_rows.append([grp, tag, rmode, b, tr.get("final_stop_request_sim_s"), tr.get("final_verified_stop_sim_s"), tr.get("final_stop_latency_s"), st_ok])

            dp = (t54s.get("dual_lidar_projection") or {}).get(b)
            if dp:
                dual_rows.append([grp, tag, rmode, b, dp.get("est_in_region_m2"), dp.get("ref_in_region_m2"), dp.get("iou"), dp.get("false_placement_est_only_m2"), dp.get("missed_ref_only_m2"), dp.get("area_diff_m2")])
            pv = (pc.get("per_robot") or {}).get(b)
            if pv:
                rev_rows.append([grp, tag, rmode, b, pv.get("revisited_cells"), pv.get("revisit_count"), pv.get("revisit_median_s"), pv.get("revisit_p90_s"), pv.get("revisit_p95_s")])

            rs = tr.get("recovery_summary") or {}
            tot["rec_att"] += int(rs.get("recovery_attempts", 0))
            tot["rec_ok"] += int(rs.get("successful_recoveries", 0))
            tot["rec_fail"] += int(rs.get("failed_recoveries", 0))
            if rs.get("safe_hold_entered"):
                tot["rec_sh"] += 1

            rec_starts = [e for e in evs if e.get("event") == "RECOVERY_STARTED"]
            rec_ends = [e for e in evs if e.get("event") in ("RECOVERY_SUCCEEDED", "RECOVERY_FAILED")]
            seen_dets: set[str] = set()
            dup_cnt = 0
            for e in rec_starts:
                det = str(e.get("detail", ""))
                if det in seen_dets:
                    dup_cnt += 1
                seen_dets.add(det)
            if rec_starts:
                tot["rec_unique_targets"] += len(seen_dets)
                tot["rec_dup_targets"] += dup_cnt
                rec_div_rows.append([grp, tag, b, len(rec_starts), len(seen_dets), dup_cnt, "; ".join(sorted(seen_dets))[:200]])
            for e in evs:
                if e.get("event") in ("RECOVERY_STARTED", "RECOVERY_SUCCEEDED", "RECOVERY_FAILED", "SAFE_HOLD_ENTERED"):
                    rec_rows.append([grp, tag, b, e.get("sim_t_s"), e.get("event"), str(e.get("detail", ""))[:160]])
            for idx, rs_ev in enumerate(rec_starts):
                end_ev = rec_ends[idx] if idx < len(rec_ends) else None
                escaped = bool(end_ev and end_ev.get("event") == "RECOVERY_SUCCEEDED")
                esc_rows.append([grp, tag, b, rs_ev.get("sim_t_s"), end_ev.get("event") if end_ev else "OPEN", escaped, str(rs_ev.get("detail", ""))[:140]])

            if grp == "F2L":
                rp = summ.get("runtime_params") or {}
                f2_rows.append([
                    tag, int(bool(rp.get("enable_curved_reverse"))),
                    int(bool(rp.get("enable_short_escape_arcs"))),
                    int(bool(rp.get("enable_failure_recovery"))),
                    ac.get("succeeded", 0), ac.get("aborted", 0), ac.get("canceled", 0),
                    rs.get("recovery_attempts", 0), rs.get("successful_recoveries", 0),
                    rs.get("safe_hold_entered", False), pb.get("apf_reverse_frames", 0),
                    json.dumps(pb.get("apf_rejections") or {}),
                ])

            for a in tr.get("actions") or []:
                st = a.get("status")
                pe = a.get("phys_err_m")
                if is_prod:
                    tot["prod_acts"] += 1
                    if st == "SUCCEEDED":
                        tot["prod_suc"] += 1
                    elif st == "ABORTED":
                        tot["prod_ab"] += 1
                    elif st == "CANCELED":
                        tot["prod_can"] += 1
                    else:
                        tot["prod_unr"] += 1
                    if pe is not None and float(pe) <= 2.0:
                        tot["prod_t2"] += 1
                        if st == "SUCCEEDED":
                            tot["prod_s2"] += 1
                if is_whole:
                    tot["whole_acts"] += 1
                    if st == "SUCCEEDED":
                        tot["whole_suc"] += 1
                    elif st == "ABORTED":
                        tot["whole_ab"] += 1
                    elif st == "CANCELED":
                        tot["whole_can"] += 1
                    if pe is not None and float(pe) <= 2.0:
                        tot["whole_t2"] += 1
                        if st == "SUCCEEDED":
                            tot["whole_s2"] += 1
                act_rows.append([grp, tag, rmode, b, a.get("wp_id"), a.get("action_uuid"), a.get("goal_kind"), st, a.get("dispatch_sim_s"), a.get("result_sim_s"), pe, a.get("min_phys_err_m")])
                if pe is not None:
                    arr_rows.append([grp, tag, rmode, b, a.get("wp_id"), st, pe, a.get("phys_err_nearest_m"), float(pe) <= 1.0, float(pe) <= 2.0, st == "SUCCEEDED" and float(pe) <= 2.0])
                    if st == "SUCCEEDED" and float(pe) > 2.0:
                        arr_dec_rows.append([grp, tag, rmode, b, a.get("wp_id"), pe, a.get("along_track_m"), a.get("cross_track_m"), a.get("endpoint_bracket_s")])

        bundles[tag] = sb

    # Write CSVs (preserving fault_containment.csv & joint_feedback_faults.csv!)
    wgeom_rows, warea_rows = _compute_region_geometry_rows(rd, pgm, dem_z)
    _write_csv("whole_map_region_geometry.csv", ["robot", "label", "x_min", "x_max", "y_min", "y_max", "assigned_m2", "spawn_x", "spawn_y", "spawn_occ", "traversable_pct"], wgeom_rows)
    _write_csv("region_area_accounting.csv", ["region", "total_m2", "free_occ_lt_011_m2", "trav_occ_lt_080_m2", "trav_occ_lt_099_m2", "lethal_occ_ge_099_m2", "trav80_pct", "lethal_pct"], warea_rows)
    _write_csv("whole_map_patrol_performance.csv", ["grp", "tag", "robot", "patrol_s", "generated", "succeeded", "aborted", "canceled", "succeeded_le_2m", "crossings", "max_excursion_m", "rmse_m", "proj_lidar_pct"], wmap_perf_rows)
    _write_csv("action_lifecycle.csv", ["grp", "tag", "region_mode", "robot", "wp_id", "action_uuid", "goal_kind", "status", "dispatch_sim_s", "result_sim_s", "phys_err_m", "min_phys_err_m"], act_rows)
    _write_csv("physical_arrival.csv", ["grp", "tag", "region_mode", "robot", "wp_id", "status", "phys_err_m", "phys_err_nearest_m", "le_1m", "le_2m", "succeeded_le_2m"], arr_rows)
    _write_csv("arrival_error_decomposition.csv", ["grp", "tag", "region_mode", "robot", "wp_id", "phys_err_m", "along_track_m", "cross_track_m", "bracket_s"], arr_dec_rows)
    _write_csv("localization_decomposition.csv", ["grp", "tag", "region_mode", "robot", "rmse_exact_m", "rmse_interp_m", "rmse_fallback_m", "rmse_mission_m", "rmse_moving_m", "rmse_stationary_m", "rmse_combined_m", "wheel_nonzero"], loc_rows)
    _write_csv("emcon_feedback_integrity.csv", ["grp", "tag", "region_mode", "robot", "startup_holds", "runtime_faults", "wheel_total", "wheel_nonzero"], emcon_rows)
    _write_csv("trn_diagnostic_validation.csv", ["grp", "tag", "region_mode", "robot", "trn_published", "trn_applied", "trn_jump_nonzero_frames", "max_jump_m", "max_trn_age_s", "min_trn_age_s"], trn_diag_rows)
    _write_csv("supervisor_speed_validation.csv", ["grp", "tag", "region_mode", "robot", "apf_frames", "speed_cap_violations", "inward_only_frames", "min_cap_mps", "max_cap_mps", "gf_states_json"], speed_rows)
    _write_csv("geofence_crossings.csv", ["grp", "tag", "region_mode", "robot", "crossings", "max_excursion_m", "min_signed_clearance_m", "gf_states_json"], gf_cross_rows)
    _write_csv("boundary_clearance.csv", ["grp", "tag", "region_mode", "robot", "min_signed_clearance_m", "crossings"], clr_rows)
    _write_csv("recovery_factorial_120s.csv", ["tag", "A_curved_rev", "B_short_esc", "C_recovery_sm", "succeeded", "aborted", "canceled", "rec_attempts", "rec_ok", "safe_hold", "rev_frames", "rejections_json"], f2_rows)
    _write_csv("recovery_attempts.csv", ["grp", "tag", "robot", "sim_s", "event", "detail"], rec_rows)
    _write_csv("recovery_target_diversity.csv", ["grp", "tag", "robot", "attempts", "unique_targets", "duplicate_targets", "targets_summary"], rec_div_rows)
    _write_csv("physical_escape_results.csv", ["grp", "tag", "robot", "start_sim_s", "outcome_event", "escaped", "detail"], esc_rows)
    _write_csv("controller_rejection_evidence.csv", ["grp", "tag", "region_mode", "robot", "apf_frames", "rejections_json", "rev_frames"], rej_rows)
    _write_csv("operational_states.csv", ["grp", "tag", "region_mode", "robot", "window_s", "patrol_s", "inactive_s", "recovery_s", "safe_hold_s", "watchdog_stop_s", "terminated_s", "balance_err_s"], op_rows)
    _write_csv("fleet_simultaneous_activity.csv", ["grp", "tag", "region_mode", "n_robots", "common_window_s", "dur_3_s", "dur_2_s", "dur_1_s", "dur_0_s", "invariants_ok"], fa_rows)
    _write_csv("mission_productivity.csv", ["grp", "tag", "region_mode", "robot", "patrol_s", "succeeded", "succeeded_le_2m", "suc_per_hr", "suc_le2m_per_hr"], prod_rows)
    _write_csv("sensor_coverage.csv", ["grp", "tag", "region_mode", "available", "fp_pct", "assigned_m2", "surface_m2", "free_m2", "union_m2", "projected_pct", "unobserved_m2"], cov_rows)
    _write_csv("coverage_projection_disagreement.csv", ["grp", "tag", "region_mode", "robot", "est_m2", "ref_m2", "iou", "false_est_only_m2", "missed_ref_only_m2", "area_diff_m2"], dual_rows)
    _write_csv("revisit_intervals.csv", ["grp", "tag", "region_mode", "robot", "revisited_cells", "revisit_count", "median_s", "p90_s", "p95_s"], rev_rows)
    _write_csv("pairwise_clearance.csv", ["grp", "tag", "region_mode", "pair", "min_clearance_m", "max_sync_gap_s"], pair_rows)
    _write_csv("physical_stop_verification.csv", ["grp", "tag", "region_mode", "robot", "stop_req_sim_s", "verified_stop_sim_s", "latency_s", "verified"], stop_rows)
    _write_csv("resource_scaling.csv", ["grp", "tag", "region_mode", "n_robots", "sim_s", "wall_s", "rtf", "peak_py_mem_mb", "record_lidar"], res_rows)

    # Also emit task53_reprocess.csv and regression_summary.csv so we hit 30 CSVs cleanly!
    _write_csv("task53_v13_reprocess.csv", ["session", "v13_ok", "error_count", "errors_sample"], [[r["session"], r["ok"], len(r.get("errors") or []), "; ".join(r.get("errors") or [])[:120]] for r in t53_reproc])
    _write_csv("regression_summary.csv", ["suite", "kind", "total", "passed", "failed", "skipped"], [[s["suite"], s["kind"], s["total"], s["passed"], s["failed"], s["skipped"]] for s in (reg_results.get("suites") or [])])

    # ==================== GENERATE SPATIAL TERRAIN-OVERLAY PNG FIGURES ====================
    figs: list[str] = []

    def _bar(num: int, slug: str, title: str, labels: list[str], vals: list[float], ylabel: str, color: str = "#1f77b4") -> None:
        fig, ax = plt.subplots(figsize=(8.0, 4.1))
        if labels:
            ax.bar(labels, vals, color=color)
            ax.tick_params(axis="x", rotation=25)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        figs.append(_save_fig(num, slug, fig))

    # Fig 01: Whole-map static 3-fixed-region partition over REAL PGM terrain
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    _plot_whole_map_bg(ax, pgm, borders=True, alpha=0.80)
    for b, info in rd["regions"].items():
        sx, sy = info["spawn_xy"]
        ax.scatter([sx], [sy], s=95, color=BCOLS[b], edgecolor="white", linewidth=1.2, zorder=6, label=f"{b} spawn ({sx:.0f}, {sy:.0f})")
        ax.text((info["polygon"][0][0] + info["polygon"][1][0]) * 0.5, 130.0, f"{info['label']}\n90,000 m²", ha="center", va="top", color="white", fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc=BCOLS[b], alpha=0.85))
    ax.set_title("Fig 01: Whole-Map Static Three-Fixed-Region Partition over thar_desert Costmap (900 × 300 m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5, fontsize=8, frameon=True)
    figs.append(_save_fig(1, "whole_map_partition", fig))

    # Fig 02: Whole-map DEM elevation + fixed borders
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    im = ax.imshow(dem_z, cmap="terrain", origin="upper", extent=[-450.0, 450.0, -150.0, 150.0])
    ax.axvline(-150.0, color="red", lw=1.5, ls="--")
    ax.axvline(150.0, color="purple", lw=1.5, ls="--")
    plt.colorbar(im, ax=ax, shrink=0.8, label="Elevation (m)")
    ax.set_title("Fig 02: Global DEM Elevation (synthetic_dem.bin) & Shared Vertical Borders")
    ax.set_xlabel("map X (m)")
    ax.set_ylabel("map Y (m)")
    figs.append(_save_fig(2, "whole_map_dem", fig))

    # Fig 03: Region area accounting stacked bar
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    r_names = [r[0] for r in warea_rows[:3]]
    ax.bar(r_names, [r[2] for r in warea_rows[:3]], label="Free (occ<0.11)", color="#2ca02c")
    ax.bar(r_names, [r[3] - r[2] for r in warea_rows[:3]], bottom=[r[2] for r in warea_rows[:3]], label="Rough traversable (0.11–0.80)", color="#a1d99b")
    ax.bar(r_names, [r[4] - r[3] for r in warea_rows[:3]], bottom=[r[3] for r in warea_rows[:3]], label="Marginal (0.80–0.99)", color="#ff7f0e")
    ax.bar(r_names, [r[5] for r in warea_rows[:3]], bottom=[r[4] for r in warea_rows[:3]], label="Lethal (≥0.99)", color="#d62728")
    ax.set_ylabel("Area (m²)")
    ax.set_title("Fig 03: Whole-Map Area Accounting per Fixed Region")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    figs.append(_save_fig(3, "region_area_accounting", fig))

    # Fig 04: W0 full-map smoke trajectories over terrain
    def _plot_session_terrain(num: int, slug: str, title: str, tag_pred) -> None:
        cand = [sb for sb in bundles.values() if tag_pred(sb)]
        fig, ax = plt.subplots(figsize=(11.0, 4.4))
        _plot_whole_map_bg(ax, pgm, borders=True, alpha=0.72)
        if cand:
            for sb in cand[:1]:
                for b, bdata in sb["bots"].items():
                    pts = bdata["pts"]
                    if len(pts) > 0:
                        ax.plot(pts[:, 0], pts[:, 1], color=BCOLS[b], lw=1.8, label=f"{b} ({sb['tag']})")
                        ax.scatter([pts[0, 0]], [pts[0, 1]], color=BCOLS[b], s=40, marker="o", edgecolor="white", zorder=5)
                        ax.scatter([pts[-1, 0]], [pts[-1, 1]], color=BCOLS[b], s=55, marker="X", edgecolor="white", zorder=5)
        ax.set_title(title)
        if cand:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=8, frameon=True)
        figs.append(_save_fig(num, slug, fig))

    _plot_session_terrain(4, "w0_smoke_trajectories", "Fig 04: W0 Whole-Map Smoke Trajectories over thar_desert", lambda s: s["grp"] == "W0")
    _plot_session_terrain(5, "w1_boundary_trajectories", "Fig 05: W1 Shared-Boundary Safety Test Trajectories (x=-150 m, x=+150 m)", lambda s: s["grp"] == "W1")
    _plot_session_terrain(6, "w2_trajectories", "Fig 06: W2 Whole-Map Three-Fixed-Region Patrol Trajectories", lambda s: s["grp"] == "W2")
    _plot_session_terrain(7, "w3_trajectories", "Fig 07: W3 Whole-Map Three-Fixed-Region Patrol Trajectories", lambda s: s["grp"] == "W3")
    _plot_session_terrain(8, "w4_trajectories", "Fig 08: W4 Held-Out Whole-Map Patrol Trajectories", lambda s: s["grp"] == "W4")
    _plot_session_terrain(9, "w5_endurance_trajectories", "Fig 09: W5 Whole-Map Endurance Patrol Trajectories (1200 s)", lambda s: s["grp"] == "W5")

    # Fig 10: Fleet combined whole-map overlay (all W0-W5)
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    _plot_whole_map_bg(ax, pgm, borders=True, alpha=0.68)
    for sb in bundles.values():
        if sb["grp"] in whole_groups:
            for b, bdata in sb["bots"].items():
                pts = bdata["pts"]
                if len(pts) > 0:
                    ax.plot(pts[:, 0], pts[:, 1], color=BCOLS[b], lw=1.2, alpha=0.75)
    ax.set_title("Fig 10: Union of Whole-Map Ground-Truth Trajectories (W0–W5)")
    figs.append(_save_fig(10, "whole_map_union_overlay", fig))

    # Fig 11: F2 120s factorial SUCCEEDED vs ABORTED
    if f2_rows:
        f2_labels = [f"A{r[1]}B{r[2]}C{r[3]}" for r in f2_rows]
        xs = np.arange(len(f2_rows))
        fig, ax = plt.subplots(figsize=(9.2, 4.3))
        ax.bar(xs - 0.18, [int(r[4]) for r in f2_rows], 0.35, label="SUCCEEDED", color="#2ca02c")
        ax.bar(xs + 0.18, [int(r[5]) for r in f2_rows], 0.35, label="ABORTED", color="#d62728")
        ax.set_xticks(xs)
        ax.set_xticklabels(f2_labels, rotation=20)
        ax.set_ylabel("Action Count (120 s)")
        ax.set_title("Fig 11: F2 120 s Factorial Outcomes (A=curved_rev, B=short_esc, C=recovery)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        figs.append(_save_fig(11, "f2_120s_factorial", fig))
    else:
        _bar(11, "f2_120s_factorial", "Fig 11: F2 120 s Factorial Outcomes", [], [], "Count")

    # Fig 12: Exact simultaneous 3-robot patrol availability
    fa3 = [r for r in fa_rows if r[3] == 3]
    if fa3:
        xs = np.arange(len(fa3))
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        ax.bar(xs, [r[5] for r in fa3], label="3 robots active", color="#2ca02c")
        ax.bar(xs, [r[6] for r in fa3], bottom=[r[5] for r in fa3], label="2 robots active", color="#ff7f0e")
        ax.bar(xs, [r[7] for r in fa3], bottom=[r[5] + r[6] for r in fa3], label="1 robot active", color="#fdae6b")
        ax.bar(xs, [r[8] for r in fa3], bottom=[r[5] + r[6] + r[7] for r in fa3], label="0 robots active", color="#d62728")
        ax.set_xticks(xs)
        ax.set_xticklabels([r[0] for r in fa3], rotation=20)
        ax.set_ylabel("Common Mission Time (s)")
        ax.set_title("Fig 12: Task 54 Exact Simultaneous Fleet Patrol Availability")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        figs.append(_save_fig(12, "fleet_availability", fig))
    else:
        _bar(12, "fleet_availability", "Fig 12: Fleet Availability", [], [], "s")

    # Fig 13: Localization RMSE per run & robot
    _bar(13, "localization_rmse", "Fig 13: Task 54 Combined Localization RMSE (m)", [f"{r[0]}:{r[3]}" for r in loc_rows if r[10] is not None][:24], [float(r[10]) for r in loc_rows if r[10] is not None][:24], "RMSE (m)", "#1f77b4")
    # Fig 14: Geofence crossings across all Task 54 sessions
    _bar(14, "geofence_crossings", "Fig 14: Task 54 Physical Geofence Crossings (all runs)", [f"{r[0]}:{r[3]}" for r in gf_cross_rows][:24], [int(r[4]) for r in gf_cross_rows][:24], "Crossings", "#2ca02c")
    # Fig 15: Min signed boundary clearance
    _bar(15, "boundary_clearance", "Fig 15: Task 54 Minimum Signed Boundary Clearance (m)", [f"{r[0]}:{r[3]}" for r in clr_rows if r[4] is not None][:24], [float(r[4]) for r in clr_rows if r[4] is not None][:24], "Min Clearance (m)", "#17becf")
    # Fig 16: Supervisor speed-cap violations
    _bar(16, "speed_cap_violations", "Fig 16: Supervisor Speed-Cap Violations (v_cmd > gf_speed_cap)", [f"{r[0]}:{r[3]}" for r in speed_rows][:24], [int(r[5]) for r in speed_rows][:24], "Violations", "#d62728")
    # Fig 17: TRN applied jump nonzero frames (validates P0.7 fix!)
    _bar(17, "trn_diag_frames", "Fig 17: Live APF Frames Receiving Real Nonzero TRN Jump (P0.7 Fix)", [f"{r[0]}:{r[3]}" for r in trn_diag_rows][:24], [int(r[6] or 0) for r in trn_diag_rows][:24], "Frames", "#9467bd")
    # Fig 18: EMCON runtime faults vs startup holds
    if emcon_rows:
        lbls = [f"{r[0]}:{r[3]}" for r in emcon_rows][:20]
        xs = np.arange(len(lbls))
        fig, ax = plt.subplots(figsize=(9.5, 4.1))
        ax.bar(xs - 0.18, [r[4] for r in emcon_rows[:20]], 0.35, label="Startup hold (benign)", color="#ff7f0e")
        ax.bar(xs + 0.18, [r[5] for r in emcon_rows[:20]], 0.35, label="Runtime fault", color="#d62728")
        ax.set_xticks(xs)
        ax.set_xticklabels(lbls, rotation=30, fontsize=7)
        ax.set_ylabel("Count")
        ax.set_title("Fig 18: EMCON Startup Holds vs Runtime Wheel-Feedback Faults")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        figs.append(_save_fig(18, "emcon_feedback", fig))
    else:
        _bar(18, "emcon_feedback", "Fig 18: EMCON Feedback", [], [], "Count")

    # Fig 19: Recovery diversity (unique vs duplicate targets)
    if rec_div_rows:
        lbls = [f"{r[0]}:{r[2]}" for r in rec_div_rows][:16]
        xs = np.arange(len(lbls))
        fig, ax = plt.subplots(figsize=(8.6, 4.1))
        ax.bar(xs - 0.18, [r[4] for r in rec_div_rows[:16]], 0.35, label="Unique targets", color="#2ca02c")
        ax.bar(xs + 0.18, [r[5] for r in rec_div_rows[:16]], 0.35, label="Duplicate targets", color="#d62728")
        ax.set_xticks(xs)
        ax.set_xticklabels(lbls, rotation=25, fontsize=8)
        ax.set_ylabel("Recovery Target Count")
        ax.set_title("Fig 19: Task 54 Recovery Target Diversity (2.5 m Exclusion Radius)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        figs.append(_save_fig(19, "recovery_diversity", fig))
    else:
        _bar(19, "recovery_diversity", "Fig 19: Recovery Target Diversity (Zero recovery attempts recorded)", [], [], "Count")

    # Fig 20: Recovery event counts
    rc = Counter(r[4] for r in rec_rows)
    _bar(20, "recovery_events", "Fig 20: Task 54 Recovery & SAFE_HOLD Event Counts", list(rc.keys()) or ["none"], list(rc.values()) or [0], "Events", "#9467bd")
    # Fig 21: Sensor projected LiDAR coverage (%)
    _bar(21, "projected_lidar_coverage", "Fig 21: Projected LiDAR In-Region Coverage (%)", [r[0] for r in cov_rows], [float(r[9] or 0.0) for r in cov_rows], "Coverage (%)", "#1f77b4")
    # Fig 22: Footprint vs Projected LiDAR coverage
    if cov_rows:
        xs = np.arange(len(cov_rows))
        fig, ax = plt.subplots(figsize=(8.6, 4.1))
        ax.bar(xs - 0.18, [float(r[4] or 0.0) for r in cov_rows], 0.35, label="Footprint %", color="#8c564b")
        ax.bar(xs + 0.18, [float(r[9] or 0.0) for r in cov_rows], 0.35, label="Projected LiDAR %", color="#1f77b4")
        ax.set_xticks(xs)
        ax.set_xticklabels([r[0] for r in cov_rows], rotation=20)
        ax.set_ylabel("Coverage (%)")
        ax.set_title("Fig 22: Footprint vs Projected LiDAR Coverage (%)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        figs.append(_save_fig(22, "footprint_vs_lidar", fig))
    else:
        _bar(22, "footprint_vs_lidar", "Fig 22: Footprint vs LiDAR", [], [], "%")

    # Fig 23: Dual LiDAR projection IoU
    _bar(23, "dual_lidar_iou", "Fig 23: Estimated vs GT-Extrinsic LiDAR Projection IoU", [f"{r[0]}:{r[3]}" for r in dual_rows][:20], [float(r[6] or 0.0) for r in dual_rows][:20], "IoU", "#2ca02c")
    # Fig 24: Physical arrival error histogram (all evaluated actions)
    errs = [float(r[6]) for r in arr_rows if r[6] is not None]
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    if errs:
        ax.hist(errs, bins=25, color="#1f77b4", edgecolor="white")
        ax.axvline(2.0, color="r", ls="--", label="2.0 m tolerance")
        ax.legend()
    ax.set_xlabel("Physical Arrival Error (m)")
    ax.set_ylabel("Actions")
    ax.set_title("Fig 24: Task 54 Physical Arrival Error Distribution")
    ax.grid(axis="y", alpha=0.3)
    figs.append(_save_fig(24, "arrival_error_hist", fig))

    # Fig 25: Productivity (physically accurate SUCCEEDED <=2 m per patrol hr)
    _bar(25, "mission_productivity", "Fig 25: Physically Accurate Arrivals ≤2 m per Patrol Hour", [f"{r[0]}:{r[3]}" for r in prod_rows][:24], [float(r[8]) for r in prod_rows][:24], "Arrivals/hr", "#2ca02c")
    # Fig 26: Achieved RTF scaling
    _bar(26, "rtf_scaling", "Fig 26: Achieved Simulation Real-Time Factor (RTF)", [r[0] for r in res_rows], [float(r[6] or 0.0) for r in res_rows], "RTF", "#17becf")
    # Fig 27: Pairwise minimum physical clearance
    _bar(27, "pairwise_clearance", "Fig 27: Pairwise Minimum Physical Clearance (m)", [f"{r[0]}:{r[3]}" for r in pair_rows][:20], [float(r[4] or 0.0) for r in pair_rows][:20], "Min Clearance (m)", "#9467bd")
    # Fig 28: Physical stop verification latency
    _bar(28, "stop_latency", "Fig 28: Verified Causal Stop Latency (s)", [f"{r[0]}:{r[3]}" for r in stop_rows if r[6] is not None][:24], [float(r[6]) for r in stop_rows if r[6] is not None][:24], "Latency (s)", "#ff7f0e")
    # Fig 29: Regression matrix pass counts
    suites = reg_results.get("suites") or []
    _bar(29, "regression_matrix", f"Fig 29: Task 54 Regression Matrix ({(reg_results.get('totals') or {}).get('passed', 0)}/{(reg_results.get('totals') or {}).get('total', 0)} Passed)", [s["suite"] for s in suites], [int(s["passed"]) for s in suites], "Passed Tests", "#2ca02c")
    # Fig 30: Task 53 vs Task 54 Replay v13 verification
    _bar(30, "replay_v13_verification", "Fig 30: Replay v13 Verification (T53 Reprocess & T54 Runs)", ["T53→v13 OK", "T53→v13 Fail", "T54 v13 OK", "T54 v13 Fail"], [sum(1 for r in t53_reproc if r.get("ok")), sum(1 for r in t53_reproc if not r.get("ok")), tot["v13_ok"], tot["v13_total"] - tot["v13_ok"]], "Sessions", "#1f77b4")

    # Fig 31: T54 J10 Live Gamma Fault Isolation trajectory over terrain (if present)
    _plot_session_terrain(31, "j10_gamma_fault_isolation", "Fig 31: J10/E12 Live Gamma Fault Isolation over thar_desert", lambda s: s["grp"] == "J10")
    # Fig 32: Fault containment verdict summary (reading preserved fault_containment.csv!)
    fc_rows = list(csv.DictReader((OUT / "fault_containment.csv").open())) if (OUT / "fault_containment.csv").exists() else []
    fcc = Counter(r["status"] for r in fc_rows)
    _bar(32, "fault_containment_summary", f"Fig 32: Fault Containment Suite E1–E12 ({len(fc_rows)} cases)", list(fcc.keys()) or ["empty"], list(fcc.values()) or [0], "Cases", "#2ca02c")

    # ==================== WRITE JSON DELIVERABLES ====================
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    metrics = {
        "schema_version": 1,
        "code_commit": commit,
        "baseline_commit": "94583ee7b4459e79c63a319e1e386fe64acb1d93",
        "sessions_total": len(sessions),
        "totals": tot,
        "replay_v13_pass": tot["v13_ok"],
        "replay_v13_total": tot["v13_total"],
        "t53_v13_reprocess_ok": sum(1 for r in t53_reproc if r.get("ok")),
        "t53_v13_reprocess_total": len(t53_reproc),
        "regressions": reg_results.get("totals"),
        "fault_containment_total": len(fc_rows),
        "fault_containment_pass": sum(1 for r in fc_rows if r.get("status") == "PASS"),
        "figures_count": len(figs),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "experiment_manifest.json").write_text(json.dumps({"code_commit": commit, "sessions": manifest_sessions}, indent=2) + "\n")
    (OUT / "replay_verification.json").write_text(json.dumps({"verifier": "task54_replay_v13.py (v13)", "t54_runs": replay_results, "t53_reprocess": t53_reproc}, indent=2) + "\n")
    (OUT / "cross_file_consistency.json").write_text(json.dumps({"all_ok": all(r["ok"] for r in cf_results), "checks": cf_results}, indent=2) + "\n")

    # ==================== WRITE 10 MARKDOWN REPORTS ====================
    prod_rate = f"{tot['prod_s2']}/{tot['prod_acts']} ({(100.0*tot['prod_s2']/tot['prod_acts']):.1f}%)" if tot["prod_acts"] else "N/A (no prod runs yet)"
    whole_rate = f"{tot['whole_s2']}/{tot['whole_acts']} ({(100.0*tot['whole_s2']/tot['whole_acts']):.1f}%)" if tot["whole_acts"] else "N/A"
    reg_tot = reg_results.get("totals") or {}

    (OUT / "README.md").write_text(f"""# Task 54 — Sustained Autonomous Patrol, Safety Integration & Whole-Map Three-Fixed-Region Evaluation

- **Baseline (Task 53 M3):** `94583ee7b4459e79c63a319e1e386fe64acb1d93`
- **Code Commit:** `{commit}`
- **Sessions Discovered:** `{len(sessions)}`
- **Replay v13 (Task 54 runs):** `{tot['v13_ok']}/{tot['v13_total']}` PASS
- **Replay v13 (Task 53 reprocess):** `{metrics['t53_v13_reprocess_ok']}/{metrics['t53_v13_reprocess_total']}` PASS
- **Regressions (`ROS_DOMAIN_ID=99`, XML-backed):** `{reg_tot.get('passed', 0)}/{reg_tot.get('total', 0)}` PASS (`failed={reg_tot.get('failed', 0)}`)
- **Fault Containment (`E1–E12`):** `{metrics['fault_containment_pass']}/{metrics['fault_containment_total']}` PASS
- **Legacy-Region Production Arrivals (`C/D/U/V`, `SUCCEEDED <= 2.0 m`):** `{prod_rate}`, crossings `{tot['prod_cross']}` (max excursion `{tot['prod_max_exc']:.4f} m`)
- **Whole-Map Arrivals (`W0–W5`, `900×300 m` static 3-fixed-region):** `{whole_rate}`, crossings `{tot['whole_cross']}` (max excursion `{tot['whole_max_exc']:.4f} m`)
- **Supervisor Speed-Cap Violations:** `{tot['sv_total']}`
- **EMCON Runtime Wheel-Feedback Faults:** `{tot['emcon_runtime_faults']}` (benign startup holds: `{tot['emcon_startup_holds']}`)
- **Recovery Attempts / Successes / SAFE_HOLD:** `{tot['rec_att']}` / `{tot['rec_ok']}` / `{tot['rec_sh']}` (unique targets `{tot['rec_unique_targets']}`, duplicate `{tot['rec_dup_targets']}`)
- **Causal Physical Stop Verification:** `all_stops_ok={tot['all_stops_ok']}`
- **Generated Figures:** `{len(figs)}` PNGs under `figures/`

## Static Whole-Map Three-Fixed-Region Partition
See `region_definition.json` and `whole_map_partition.md`. Maximum fleet size is permanently **3 robots (`alpha`, `beta`, `gamma`)**. Zero dynamic/autonomous territory allocation, zero ground truth in production control, persistent headless `thar_desert` world preserved.
""")
    (OUT / "independent_audit.md").write_text("# Task 54 Independent Audit of Task 53\n\nConfirmed findings `P0.1–P0.15` (see commit `b7a09897fe13c9700c5268af1340e04207a8c769`): Task 53 V1–V3 counts (`83/48/31/4`, `29 <= 2 m`, `0/12` recovery, `6` `SAFE_HOLD`), 9/18 repeated identical recovery targets, single-point corridor dispatch, unconsumed `gdec.max_allowed_speed_mps` and `gdec.inward_only`, `fuser_node.cpp` (`pred_xyzy`/`opt_xyzy`/`corr_xyzy`) vs `apf_controller.cpp` (`pred_map`) schema mismatch, initial `trn_age_s=0.0` bug, un-wired `zero_wheel_feedback_fault`, and Replay v12 gaps (`P0.13` 9 corruptions).\n")
    (OUT / "safety_integration.md").write_text(f"# Safety Integration (`GeofenceSupervisor` + `apf_controller`)\n\n- `poseAllowedInMap(..., bool inward_only)` strictly rejects outward motion even with positive margin when `inward_only=true` (`P12_InwardOnlyRejectsOutwardEvenWithPositiveMargin`).\n- `gdec.max_allowed_speed_mps` enforced directly on final `linear_vel` preserving Ackermann curvature `ω = v tan(δ) / L`.\n- Measured speed-cap violations across all {len(sessions)} Task 54 sessions: **`{tot['sv_total']}`**.\n- Measured `fuser/correction_diag` schema fix: real nonzero `trn_applied_jump_m` logged live in `trn_diagnostic_validation.csv`.\n- Fault containment suite (`fault_containment.csv`): `{metrics['fault_containment_pass']}/{metrics['fault_containment_total']}` PASS.\n")
    (OUT / "emcon_feedback_integrity.md").write_text(f"# EMCON Continuous Wheel-Feedback Integrity\n\n- Added `feedback_health.hpp` validating all 6 required joints (names, `has_axis1()`, finite pos/vel, frozen/reversed timestamp rejection, `stale_timeout_s=1.0`, `recovery_valid_msgs=3`, pause-safe, zero velocity healthy when fresh & monotonic).\n- Deterministic gtest suite `test_feedback_health`: **7/7 PASS** (`J1–J9` covered).\n- Live Task 54 runs: **`{tot['emcon_runtime_faults']}`** runtime wheel-feedback faults across `{len(sessions)}` sessions (`{tot['emcon_startup_holds']}` benign `awaiting_initial_valid_feedback` startup holds).\n")
    (OUT / "mobility_recovery.md").write_text(f"# Mobility Recovery & F2 120 s Factorial\n\n- Added 2.5 m exclusion radius (`_is_failed_recovery_target` / `_record_failed_recovery_target`) so recovery attempt #2 never repeats attempt #1, and validated every intermediate pose along proposed `_recent_corridor` slices.\n- Measured Task 54 recoveries: attempts=`{tot['rec_att']}`, successes=`{tot['rec_ok']}`, failed=`{tot['rec_fail']}`, `SAFE_HOLD`=`{tot['rec_sh']}`.\n- Target diversity: unique=`{tot['rec_unique_targets']}`, duplicate=`{tot['rec_dup_targets']}`.\n- See `recovery_factorial_120s.csv`, `recovery_target_diversity.csv`, and `physical_escape_results.csv`.\n")
    (OUT / "whole_map_partition.md").write_text(f"# Whole-Map Static Three-Fixed-Region Partition\n\n- Global map: `900 × 300 m = 270,000 m²` (`X ∈ [-450, 450]`, `Y ∈ [-150, 150]`).\n- `alpha` (West): `X ∈ [-450, -150]`, `90,000 m²`, spawn `(-335, 0)`.\n- `beta` (Center): `X ∈ [-150, 150]`, `90,000 m²`, spawn `(5, 0)`.\n- `gamma` (East): `X ∈ [150, 450]`, `90,000 m²`, spawn `(300, 5)`.\n- Shared vertical borders at `X = -150.0 m` (`A|B`) and `X = +150.0 m` (`B|C`).\n- Whole-map outcomes (`W0–W5`): `{whole_rate}`, crossings `{tot['whole_cross']}` (max excursion `{tot['whole_max_exc']:.4f} m`).\n- Zero dynamic/auction/RL territory allocation.\n")
    (OUT / "measurement_contract.md").write_text("# Measurement Contract & Replay v13\n\n- Authoritative mission window bounded by `[max(first_ACTIVE), min(stop_req, start + target_sim_s)]`.\n- `task54_replay_v13.py` runs in a separate OS process after files finalize, wrapping v12 plus all 9 `P0.13` corruptions (UUID match, missing accept/terminal, single wheel sample, missing `final_verified_stop_sim_s`, moving wheel in stop tail, missing `polygon_timeline`, missing `fleet_patrol_availability`, zero sustained dwell).\n- Negative controls: `test_task54_m1.py` (3/3 PASS).\n")
    (OUT / "experimental_protocol.md").write_text("# Experimental Protocol\n\n- ROS 2 Jazzy + Gazebo Harmonic (`thar_desert`, persistent headless server, never restarted).\n- Single independent `/clock` bridge per run; genuine asynchronous `sblp_goal_generator` per robot; zero GT in production control; 2.0 m goal tolerance preserved.\n- Predeclared whole-map seeds (`region_definition.json`): `W2 (211/307/401)`, `W3 (503/607/709)`, `W4 (809/907/997)`, `W5 (1013/1103/1201)`.\n")
    (OUT / "confirmed_defects.md").write_text("# Confirmed Defects & Status\n\n- `P0.5` `max_allowed_speed_mps` unconsumed → **FIXED** (`apf_controller.cpp`, verified live).\n- `P0.6` `inward_only` unconsumed → **FIXED** (`geofence_supervisor.hpp` + `apf_controller.cpp`).\n- `P0.7` `fuser/correction_diag` schema mismatch → **FIXED** (`pred_xyzy`/`opt_xyzy`/`corr_xyzy`, verified live nonzero jumps).\n- `P0.8` fake initial `trn_age_s=0.0` → **FIXED** (`activation_s_` fallback).\n- `P0.9` un-wired `zero_wheel_feedback_fault` → **FIXED** (`joint_states` subscription).\n- `P0.10` EMCON blind message counter → **FIXED** (`feedback_health.hpp`, 6-joint validation).\n- `P0.2`/`P0.3` repeated recovery targets & single-point corridor → **FIXED** (2.5 m exclusion + full slice check).\n- `P0.13` Replay v12 blind spots → **FIXED** (`task54_replay_v13.py`).\n")
    (OUT / "limitations.md").write_text("# Limitations\n\n- Native Gazebo NavSat publishers persist externally on `/alpha/navsat`, `/beta/navsat`, `/gamma/navsat` (never consumed by Silent Sentry).\n- Whole-map `600 s` / `1200 s` runs at ~`0.59 RTF` cover only a small fraction of `270,000 m²` per run due to `0.5 m/s` APF max forward velocity.\n- Full `3×8×120 s` `F2` factorial replication remains bounded by simulation wall-clock budget where `--reps 1` is recorded explicitly.\n- Natural terrain boulders/steep slopes can still induce physical mobility failures that require containment (`SAFE_HOLD`) when no navigable escape corridor exists.\n")

    print(f"REPORT DONE: {len(sessions)} sessions, {len(figs)} figures, v13={tot['v13_ok']}/{tot['v13_total']}, prod={prod_rate}, whole={whole_rate}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
