"""Task 49 P5: Read-only fleet coverage, revisit, and trajectory diversity evaluator.

Never influences SBLP waypoint generation. Separates:
1. Physical footprint coverage (exact rotated `ALPHA_FULL_COLLISION_BOUNDS` rasterization).
2. Proximity coverage (explicit evaluation radii, e.g. 2.0 m and 5.0 m).
3. Combined fleet coverage using strict spatial union (never double-counts overlaps).
4. Revisited cells, revisit frequency, mean revisit interval, newly explored vs revisited.
5. Coverage efficiency (m^2 / m travelled, m^2 / sim-min) and grid resolution sensitivity.
6. Trajectory diversity (heading entropy, step-length stats, tortuosity, translation-normalized
   pairwise similarity).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, point_in_polygon


def _region_mask(xs: np.ndarray, ys: np.ndarray, polygon: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros((len(ys), len(xs)), dtype=bool)
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            if point_in_polygon(float(x), float(y), polygon, include_boundary=True):
                mask[r, c] = True
    return mask


def _rasterize_footprint(
    visit_counts: np.ndarray,
    last_visit_s: np.ndarray,
    revisit_intervals: list[float],
    in_visit: np.ndarray,
    x: float,
    y: float,
    yaw: float,
    t_s: float,
    ox: float,
    oy: float,
    res: float,
    bounds: tuple[float, float, float, float],
    revisit_cooldown_s: float = 5.0,
) -> None:
    h, w = visit_counts.shape
    min_x, max_x, min_y, max_y = bounds
    rad = math.hypot(max(abs(min_x), abs(max_x)), max(abs(min_y), abs(max_y)))
    c0 = max(0, int(math.floor((x - rad - ox) / res)))
    c1 = min(w - 1, int(math.ceil((x + rad - ox) / res)))
    r0 = max(0, int(math.floor((y - rad - oy) / res)))
    r1 = min(h - 1, int(math.ceil((y + rad - oy) / res)))
    ca, sa = math.cos(yaw), math.sin(yaw)
    for r in range(r0, r1 + 1):
        cy = oy + (r + 0.5) * res
        dy = cy - y
        for c in range(c0, c1 + 1):
            cx = ox + (c + 0.5) * res
            dx = cx - x
            bx = ca * dx + sa * dy
            by = -sa * dx + ca * dy
            if min_x <= bx <= max_x and min_y <= by <= max_y:
                if not in_visit[r, c]:
                    if visit_counts[r, c] > 0 and (t_s - last_visit_s[r, c]) >= revisit_cooldown_s:
                        revisit_intervals.append(t_s - float(last_visit_s[r, c]))
                        visit_counts[r, c] += 1
                        last_visit_s[r, c] = t_s
                    elif visit_counts[r, c] == 0:
                        visit_counts[r, c] = 1
                        last_visit_s[r, c] = t_s
                    in_visit[r, c] = True
            else:
                in_visit[r, c] = False


def _rasterize_disk(
    covered: np.ndarray,
    x: float,
    y: float,
    radius: float,
    ox: float,
    oy: float,
    res: float,
) -> None:
    h, w = covered.shape
    r2 = radius * radius
    c0 = max(0, int(math.floor((x - radius - ox) / res)))
    c1 = min(w - 1, int(math.ceil((x + radius - ox) / res)))
    r0 = max(0, int(math.floor((y - radius - oy) / res)))
    r1 = min(h - 1, int(math.ceil((y + radius - oy) / res)))
    for r in range(r0, r1 + 1):
        dy = (oy + (r + 0.5) * res) - y
        for c in range(c0, c1 + 1):
            dx = (ox + (c + 0.5) * res) - x
            if dx * dx + dy * dy <= r2:
                covered[r, c] = True


def evaluate_robot_and_fleet_coverage(
    poses_by_bot: dict[str, list[dict[str, Any]]],
    regions_by_bot: dict[str, list[tuple[float, float]]],
    *,
    resolution_m: float = 1.0,
    proximity_radii_m: tuple[float, ...] = (2.0, 5.0),
    sample_stride_s: float = 0.5,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
    revisit_cooldown_s: float = 5.0,
    timeseries_step_s: float = 30.0,
) -> dict[str, Any]:
    """Evaluate exact per-robot and spatial-union fleet coverage metrics."""
    bots = sorted(regions_by_bot.keys())
    all_pts = [pt for poly in regions_by_bot.values() for pt in poly]
    pad = max(proximity_radii_m) + 2.0
    ox = math.floor(min(p[0] for p in all_pts) - pad)
    oy = math.floor(min(p[1] for p in all_pts) - pad)
    xmax = math.ceil(max(p[0] for p in all_pts) + pad)
    ymax = math.ceil(max(p[1] for p in all_pts) + pad)
    w = int(round((xmax - ox) / resolution_m))
    h = int(round((ymax - oy) / resolution_m))
    xs = ox + (np.arange(w) + 0.5) * resolution_m
    ys = oy + (np.arange(h) + 0.5) * resolution_m
    cell_area = resolution_m * resolution_m

    per_bot: dict[str, Any] = {}
    fleet_fp_union = np.zeros((h, w), dtype=bool)
    fleet_region_union = np.zeros((h, w), dtype=bool)
    fleet_prox_unions = {r: np.zeros((h, w), dtype=bool) for r in proximity_radii_m}
    overlap_fp = np.zeros((h, w), dtype=int)
    per_bot_fp_masks: dict[str, np.ndarray] = {}
    ts_records: list[dict[str, Any]] = []

    for b in bots:
        reg_mask = _region_mask(xs, ys, regions_by_bot[b])
        fleet_region_union |= reg_mask
        reg_area = float(np.sum(reg_mask)) * cell_area
        visits = np.zeros((h, w), dtype=np.int32)
        last_v = np.full((h, w), -1e18, dtype=np.float64)
        in_v = np.zeros((h, w), dtype=bool)
        prox_masks = {rad: np.zeros((h, w), dtype=bool) for rad in proximity_radii_m}
        revisit_intervals: list[float] = []

        raw = [p for p in poses_by_bot.get(b, []) if p.get("src_sim_s") is not None]
        raw.sort(key=lambda p: float(p["src_sim_s"]))
        dist_m = 0.0
        t_start = float(raw[0]["src_sim_s"]) if raw else 0.0
        t_end = float(raw[-1]["src_sim_s"]) if raw else 0.0
        last_sample_t = -1e18
        next_ts = t_start + timeseries_step_s
        prev_xy: tuple[float, float] | None = None
        for p in raw:
            ts = float(p["src_sim_s"])
            x, y, yaw = float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))
            if prev_xy is not None:
                dist_m += math.hypot(x - prev_xy[0], y - prev_xy[1])
            prev_xy = (x, y)
            if ts - last_sample_t >= sample_stride_s:
                _rasterize_footprint(visits, last_v, revisit_intervals, in_v, x, y, yaw, ts, ox, oy, resolution_m, bounds, revisit_cooldown_s)
                for rad in proximity_radii_m:
                    _rasterize_disk(prox_masks[rad], x, y, rad, ox, oy, resolution_m)
                last_sample_t = ts
            if ts >= next_ts:
                fp_in = (visits > 0) & reg_mask
                rev_in = (visits > 1) & reg_mask
                u_area = float(np.sum(fp_in)) * cell_area
                ts_records.append({
                    "robot_id": b, "elapsed_s": round(ts - t_start, 2), "sim_s": round(ts, 2),
                    "unique_fp_m2": round(u_area, 2), "coverage_pct": round(100.0 * u_area / max(1e-9, reg_area), 3),
                    "revisited_m2": round(float(np.sum(rev_in)) * cell_area, 2), "dist_m": round(dist_m, 2),
                })
                next_ts += timeseries_step_s

        fp_mask = (visits > 0) & reg_mask
        rev_mask = (visits > 1) & reg_mask
        per_bot_fp_masks[b] = fp_mask
        fleet_fp_union |= fp_mask
        overlap_fp += fp_mask.astype(int)
        for rad in proximity_radii_m:
            fleet_prox_unions[rad] |= (prox_masks[rad] & reg_mask)

        u_area = float(np.sum(fp_mask)) * cell_area
        rev_area = float(np.sum(rev_mask)) * cell_area
        dur_min = max(1e-6, (t_end - t_start) / 60.0) if t_end > t_start else 0.0
        per_bot[b] = {
            "assigned_area_m2": round(reg_area, 2),
            "travelled_m": round(dist_m, 3),
            "duration_sim_s": round(max(0.0, t_end - t_start), 2),
            "unique_fp_area_m2": round(u_area, 2),
            "fp_coverage_pct": round(100.0 * u_area / max(1e-9, reg_area), 3),
            "unvisited_pct": round(100.0 * max(0.0, reg_area - u_area) / max(1e-9, reg_area), 3),
            "revisited_area_m2": round(rev_area, 2),
            "revisit_count": int(np.sum(np.maximum(0, visits[reg_mask] - 1))),
            "mean_revisit_interval_s": round(float(np.mean(revisit_intervals)), 2) if revisit_intervals else None,
            "m2_per_metre": round(u_area / dist_m, 4) if dist_m > 0 else 0.0,
            "m2_per_sim_min": round(u_area / dur_min, 2) if dur_min > 0 else 0.0,
            "proximity_coverage_pct": {
                f"{rad:.1f}m": round(100.0 * float(np.sum(prox_masks[rad] & reg_mask)) * cell_area / max(1e-9, reg_area), 3)
                for rad in proximity_radii_m
            },
            "visit_grid": (visits * reg_mask.astype(np.int32)).tolist(),
        }

    total_reg_area = float(np.sum(fleet_region_union)) * cell_area
    union_fp_area = float(np.sum(fleet_fp_union)) * cell_area
    overlap_area = float(np.sum(overlap_fp >= 2)) * cell_area
    cov_pcts = [per_bot[b]["fp_coverage_pct"] for b in bots]
    imbalance = (max(cov_pcts) - min(cov_pcts)) if cov_pcts else 0.0

    return {
        "resolution_m": resolution_m,
        "origin_xy": [ox, oy],
        "grid_shape": [h, w],
        "per_robot": per_bot,
        "fleet_union": {
            "assigned_area_m2": round(total_reg_area, 2),
            "unique_fp_area_m2": round(union_fp_area, 2),
            "fp_coverage_pct": round(100.0 * union_fp_area / max(1e-9, total_reg_area), 3),
            "inter_robot_overlap_m2": round(overlap_area, 2),
            "coverage_imbalance_pct_pts": round(imbalance, 3),
            "proximity_coverage_pct": {
                f"{rad:.1f}m": round(100.0 * float(np.sum(fleet_prox_unions[rad])) * cell_area / max(1e-9, total_reg_area), 3)
                for rad in proximity_radii_m
            },
        },
        "timeseries": ts_records,
    }


def compute_trajectory_diversity(poses_by_bot: dict[str, list[dict[str, Any]]], n_resample: int = 80) -> dict[str, Any]:
    """Compute heading entropy, tortuosity, and translation-normalized pairwise trajectory similarity."""
    bots = sorted(poses_by_bot.keys())
    per_bot: dict[str, Any] = {}
    resampled: dict[str, np.ndarray] = {}
    for b in bots:
        raw = sorted([p for p in poses_by_bot.get(b, []) if p.get("src_sim_s") is not None], key=lambda p: float(p["src_sim_s"]))
        if len(raw) < 2:
            per_bot[b] = {"path_len_m": 0.0, "net_disp_m": 0.0, "tortuosity": 1.0, "heading_entropy_bits": 0.0}
            continue
        pts = np.array([[float(p["x"]), float(p["y"])] for p in raw], dtype=np.float64)
        diffs = np.diff(pts, axis=0)
        segs = np.hypot(diffs[:, 0], diffs[:, 1])
        path_len = float(np.sum(segs))
        net_disp = float(math.hypot(*(pts[-1] - pts[0])))
        tort = (path_len / net_disp) if net_disp > 1e-6 else float("inf")
        # Heading entropy over 12 x 30-deg bins for moving steps
        mv = diffs[segs >= 0.05]
        if len(mv) > 0:
            angs = np.arctan2(mv[:, 1], mv[:, 0])
            hist, _ = np.histogram(angs, bins=12, range=(-math.pi, math.pi))
            probs = hist[hist > 0] / float(np.sum(hist))
            ent = float(-np.sum(probs * np.log2(probs)))
        else:
            ent = 0.0
        per_bot[b] = {
            "path_len_m": round(path_len, 3),
            "net_disp_m": round(net_disp, 3),
            "tortuosity": round(tort, 3) if math.isfinite(tort) else -1.0,
            "heading_entropy_bits": round(ent, 3),
        }
        # Translation-normalized arc-length-resampled curve
        rel = pts - pts[0]
        cum = np.concatenate([[0.0], np.cumsum(segs)])
        if cum[-1] > 1e-6:
            grid = np.linspace(0.0, cum[-1], n_resample)
            resampled[b] = np.column_stack([np.interp(grid, cum, rel[:, 0]), np.interp(grid, cum, rel[:, 1])])
        else:
            resampled[b] = np.zeros((n_resample, 2))

    pairwise_norm_rmsd: dict[str, float] = {}
    for i in range(len(bots)):
        for j in range(i + 1, len(bots)):
            bi, bj = bots[i], bots[j]
            if bi in resampled and bj in resampled:
                rmsd = float(np.sqrt(np.mean(np.sum((resampled[bi] - resampled[bj]) ** 2, axis=1))))
                pairwise_norm_rmsd[f"{bi}_{bj}"] = round(rmsd, 3)

    return {"per_robot": per_bot, "pairwise_translation_normalized_rmsd_m": pairwise_norm_rmsd}
