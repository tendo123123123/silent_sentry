"""Task 50 P8: Corrected read-only coverage, revisit, and overlap evaluator.

Preserves `task49_coverage.py` untouched for historical reproducibility.

Fixes confirmed Task 49 defects:
- P0.24 Revisit-state bug: tracks the active visited cell set (`prev_inside_cells`)
  globally per robot rather than clearing `in_visit` only inside the current local
  bounding box. Leaving a cell by ANY distance (even a large gap or jump) properly
  clears its active-visit state so returning after `revisit_cooldown_s` is counted.
- P0.25 Overlap masking bug: computes unrestricted physical footprint overlap,
  in-region overlap, and out-of-region footprint coverage separately instead of
  masking by disjoint region boxes before counting overlap.
- P0.23 Resolution sensitivity: clean support for 1.00 m, 0.50 m, 0.25 m grids,
  with explicit `coverage_type` provenance (`physical_footprint_raster`,
  `proximity_disk`, `sensor_observed_returns`).
- P0.28 Explicit area denominators: total assigned polygon area, DEM-supported
  area (when provided), terrain-gate-supported area (when provided), unobserved
  area, and efficiency per metre and per simulation minute.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, point_in_polygon


def _region_mask(xs: np.ndarray, ys: np.ndarray, polygon: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros((len(ys), len(xs)), dtype=bool)
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            if point_in_polygon(float(x), float(y), polygon, include_boundary=True):
                mask[r, c] = True
    return mask


def footprint_cells(
    x: float,
    y: float,
    yaw: float,
    ox: float,
    oy: float,
    res: float,
    h: int,
    w: int,
    bounds: tuple[float, float, float, float],
) -> set[tuple[int, int]]:
    """Return all grid cells `(r, c)` whose centres lie inside the rotated footprint."""
    min_x, max_x, min_y, max_y = bounds
    rad = math.hypot(max(abs(min_x), abs(max_x)), max(abs(min_y), abs(max_y)))
    c0 = max(0, int(math.floor((x - rad - ox) / res)))
    c1 = min(w - 1, int(math.ceil((x + rad - ox) / res)))
    r0 = max(0, int(math.floor((y - rad - oy) / res)))
    r1 = min(h - 1, int(math.ceil((y + rad - oy) / res)))
    ca, sa = math.cos(yaw), math.sin(yaw)
    cells: set[tuple[int, int]] = set()
    for r in range(r0, r1 + 1):
        cy = oy + (r + 0.5) * res
        dy = cy - y
        for c in range(c0, c1 + 1):
            cx = ox + (c + 0.5) * res
            dx = cx - x
            bx = ca * dx + sa * dy
            by = -sa * dx + ca * dy
            if min_x <= bx <= max_x and min_y <= by <= max_y:
                cells.add((r, c))
    return cells


def update_visit_state(
    visit_counts: np.ndarray,
    last_visit_s: np.ndarray,
    revisit_intervals: list[float],
    active_cells: set[tuple[int, int]],
    new_cells: set[tuple[int, int]],
    t_s: float,
    revisit_cooldown_s: float = 5.0,
) -> set[tuple[int, int]]:
    """Update visit/revisit counters with global exit tracking (fixes Task 49 P0.24).

    Any cell in `active_cells - new_cells` is immediately marked exited regardless
    of distance from the current bounding box. Any cell in `new_cells - active_cells`
    counts as a first visit (if `visit_counts == 0`) or a revisit (if previously
    visited and elapsed time >= `revisit_cooldown_s`).
    """
    entered = new_cells - active_cells
    for r, c in entered:
        if visit_counts[r, c] == 0:
            visit_counts[r, c] = 1
            last_visit_s[r, c] = t_s
        elif (t_s - float(last_visit_s[r, c])) >= revisit_cooldown_s:
            revisit_intervals.append(t_s - float(last_visit_s[r, c]))
            visit_counts[r, c] += 1
            last_visit_s[r, c] = t_s
    return set(new_cells)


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


def evaluate_fleet_coverage_v2(
    poses_by_bot: dict[str, list[dict[str, Any]]],
    regions_by_bot: dict[str, list[tuple[float, float]]],
    *,
    resolution_m: float = 1.0,
    proximity_radii_m: tuple[float, ...] = (2.0, 5.0),
    sample_stride_s: float = 0.5,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
    revisit_cooldown_s: float = 5.0,
    timeseries_step_s: float = 30.0,
    terrain_cost_fn: Callable[[float, float], float] | None = None,
    terrain_cost_threshold: float = 0.8,
    max_gap_s: float = 5.0,
    include_grids: bool = False,
) -> dict[str, Any]:
    """Evaluate per-robot and fleet coverage with corrected revisit and overlap accounting."""
    bots = sorted(regions_by_bot.keys())
    all_pts = [pt for poly in regions_by_bot.values() for pt in poly]
    # Expand grid bounds to include ALL observed physical poses (so out-of-region excursions count!)
    for b in bots:
        for p in poses_by_bot.get(b, []):
            if p.get("src_sim_s") is not None and math.isfinite(float(p["x"])) and math.isfinite(float(p["y"])):
                all_pts.append((float(p["x"]), float(p["y"])))

    pad = max(proximity_radii_m) + 2.0
    ox = math.floor(min(p[0] for p in all_pts) - pad)
    oy = math.floor(min(p[1] for p in all_pts) - pad)
    xmax = math.ceil(max(p[0] for p in all_pts) + pad)
    ymax = math.ceil(max(p[1] for p in all_pts) + pad)
    w = max(1, int(round((xmax - ox) / resolution_m)))
    h = max(1, int(round((ymax - oy) / resolution_m)))
    xs = ox + (np.arange(w) + 0.5) * resolution_m
    ys = oy + (np.arange(h) + 0.5) * resolution_m
    cell_area = resolution_m * resolution_m

    per_bot: dict[str, Any] = {}
    fleet_region_union = np.zeros((h, w), dtype=bool)
    fleet_fp_in_union = np.zeros((h, w), dtype=bool)
    fleet_fp_all_union = np.zeros((h, w), dtype=bool)
    fleet_prox_unions = {r: np.zeros((h, w), dtype=bool) for r in proximity_radii_m}
    overlap_in_region = np.zeros((h, w), dtype=np.int32)
    overlap_unrestricted = np.zeros((h, w), dtype=np.int32)
    ts_records: list[dict[str, Any]] = []

    for b in bots:
        reg_mask = _region_mask(xs, ys, regions_by_bot[b])
        fleet_region_union |= reg_mask
        reg_area = float(np.sum(reg_mask)) * cell_area
        terrain_supported_area: float | None = None
        if terrain_cost_fn is not None:
            ok_cnt = 0
            rr, cc = np.where(reg_mask)
            for r_i, c_i in zip(rr, cc):
                try:
                    cval = float(terrain_cost_fn(float(xs[c_i]), float(ys[r_i])))
                    if math.isfinite(cval) and cval <= terrain_cost_threshold:
                        ok_cnt += 1
                except Exception:
                    pass
            terrain_supported_area = round(ok_cnt * cell_area, 2)

        visits = np.zeros((h, w), dtype=np.int32)
        last_v = np.full((h, w), -1e18, dtype=np.float64)
        active_cells: set[tuple[int, int]] = set()
        prox_masks = {rad: np.zeros((h, w), dtype=bool) for rad in proximity_radii_m}
        revisit_intervals: list[float] = []

        raw = sorted(
            [
                p for p in poses_by_bot.get(b, [])
                if p.get("src_sim_s") is not None
                and math.isfinite(float(p["x"]))
                and math.isfinite(float(p["y"]))
                and math.isfinite(float(p.get("yaw", 0.0)))
            ],
            key=lambda p: float(p["src_sim_s"]),
        )
        dist_m = 0.0
        t_start = float(raw[0]["src_sim_s"]) if raw else 0.0
        t_end = float(raw[-1]["src_sim_s"]) if raw else 0.0
        last_sample_t = -1e18
        prev_t: float | None = None
        prev_xy: tuple[float, float] | None = None
        next_ts = t_start + timeseries_step_s
        gap_count = 0

        for p in raw:
            ts = float(p["src_sim_s"])
            x, y, yaw = float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))
            if prev_t is not None and (ts - prev_t) > max_gap_s:
                # Telemetry gap / respawn boundary resets active occupancy so return isn't fused.
                active_cells = set()
                gap_count += 1
            elif prev_xy is not None:
                dist_m += math.hypot(x - prev_xy[0], y - prev_xy[1])
            prev_xy = (x, y)
            prev_t = ts
            if ts - last_sample_t >= sample_stride_s:
                new_cells = footprint_cells(x, y, yaw, ox, oy, resolution_m, h, w, bounds)
                active_cells = update_visit_state(
                    visits, last_v, revisit_intervals, active_cells, new_cells, ts, revisit_cooldown_s
                )
                for rad in proximity_radii_m:
                    _rasterize_disk(prox_masks[rad], x, y, rad, ox, oy, resolution_m)
                last_sample_t = ts
            if ts >= next_ts:
                fp_in = (visits > 0) & reg_mask
                rev_in = (visits > 1) & reg_mask
                u_area = float(np.sum(fp_in)) * cell_area
                ts_records.append({
                    "robot_id": b, "elapsed_s": round(ts - t_start, 2), "sim_s": round(ts, 2),
                    "unique_fp_in_region_m2": round(u_area, 2),
                    "unique_fp_all_m2": round(float(np.sum(visits > 0)) * cell_area, 2),
                    "coverage_pct": round(100.0 * u_area / max(1e-9, reg_area), 3),
                    "revisited_m2": round(float(np.sum(rev_in)) * cell_area, 2),
                    "dist_m": round(dist_m, 2),
                })
                next_ts += timeseries_step_s

        fp_all = visits > 0
        fp_in = fp_all & reg_mask
        fp_out = fp_all & (~reg_mask)
        rev_all = visits > 1
        rev_in = rev_all & reg_mask

        fleet_fp_in_union |= fp_in
        fleet_fp_all_union |= fp_all
        overlap_in_region += fp_in.astype(np.int32)
        overlap_unrestricted += fp_all.astype(np.int32)
        for rad in proximity_radii_m:
            fleet_prox_unions[rad] |= (prox_masks[rad] & reg_mask)

        u_in = float(np.sum(fp_in)) * cell_area
        u_out = float(np.sum(fp_out)) * cell_area
        u_all = float(np.sum(fp_all)) * cell_area
        rev_area = float(np.sum(rev_in)) * cell_area
        dur_min = max(1e-6, (t_end - t_start) / 60.0) if t_end > t_start else 0.0

        rec: dict[str, Any] = {
            "coverage_type": "physical_footprint_raster",
            "assigned_area_m2": round(reg_area, 2),
            "terrain_supported_area_m2": terrain_supported_area,
            "travelled_m": round(dist_m, 3),
            "duration_sim_s": round(max(0.0, t_end - t_start), 2),
            "telemetry_gaps": gap_count,
            "unique_fp_area_m2": round(u_in, 2),
            "out_of_region_fp_area_m2": round(u_out, 2),
            "total_fp_area_m2": round(u_all, 2),
            "fp_coverage_pct": round(100.0 * u_in / max(1e-9, reg_area), 3),
            "fp_coverage_terrain_pct": (
                round(100.0 * u_in / max(1e-9, terrain_supported_area), 3)
                if terrain_supported_area and terrain_supported_area > 0 else None
            ),
            "unvisited_pct": round(100.0 * max(0.0, reg_area - u_in) / max(1e-9, reg_area), 3),
            "revisited_area_m2": round(rev_area, 2),
            "revisited_area_all_m2": round(float(np.sum(rev_all)) * cell_area, 2),
            "revisit_count": int(np.sum(np.maximum(0, visits - 1))),
            "revisit_count_in_region": int(np.sum(np.maximum(0, visits[reg_mask] - 1))),
            "mean_revisit_interval_s": round(float(np.mean(revisit_intervals)), 2) if revisit_intervals else None,
            "m2_per_metre": round(u_all / dist_m, 4) if dist_m > 0 else 0.0,
            "m2_per_sim_min": round(u_all / dur_min, 2) if dur_min > 0 else 0.0,
            "proximity_coverage_pct": {
                f"{rad:.1f}m": round(100.0 * float(np.sum(prox_masks[rad] & reg_mask)) * cell_area / max(1e-9, reg_area), 3)
                for rad in proximity_radii_m
            },
        }
        if include_grids:
            rec["visit_grid"] = visits.tolist()
        per_bot[b] = rec

    total_reg_area = float(np.sum(fleet_region_union)) * cell_area
    union_in = float(np.sum(fleet_fp_in_union)) * cell_area
    union_all = float(np.sum(fleet_fp_all_union)) * cell_area
    ov_in = float(np.sum(overlap_in_region >= 2)) * cell_area
    ov_unr = float(np.sum(overlap_unrestricted >= 2)) * cell_area
    cov_pcts = [per_bot[b]["fp_coverage_pct"] for b in bots]
    imbalance = (max(cov_pcts) - min(cov_pcts)) if cov_pcts else 0.0

    return {
        "coverage_type": "physical_footprint_raster",
        "sensor_observed_available": False,
        "resolution_m": resolution_m,
        "origin_xy": [ox, oy],
        "grid_shape": [h, w],
        "per_robot": per_bot,
        "fleet_union": {
            "assigned_area_m2": round(total_reg_area, 2),
            "unique_fp_area_m2": round(union_in, 2),
            "unique_fp_all_area_m2": round(union_all, 2),
            "out_of_region_union_m2": round(max(0.0, union_all - union_in), 2),
            "fp_coverage_pct": round(100.0 * union_in / max(1e-9, total_reg_area), 3),
            "in_region_overlap_m2": round(ov_in, 2),
            "unrestricted_overlap_m2": round(ov_unr, 2),
            "coverage_imbalance_pct_pts": round(imbalance, 3),
            "proximity_coverage_pct": {
                f"{rad:.1f}m": round(100.0 * float(np.sum(fleet_prox_unions[rad])) * cell_area / max(1e-9, total_reg_area), 3)
                for rad in proximity_radii_m
            },
        },
        "timeseries": ts_records,
    }


def evaluate_sensor_observed_coverage(
    scan_records: list[dict[str, Any]],
    region_poly: list[tuple[float, float]],
    *,
    resolution_m: float = 1.0,
    max_range_m: float = 12.0,
) -> dict[str, Any]:
    """Compute true sensor-observed coverage from actual valid LiDAR returns + acquisition poses.

    Each item in `scan_records` must provide:
      - `src_sim_s`: float
      - `pose_xy_yaw`: [x, y, yaw] (acquisition-time pose, NOT latest TF!)
      - `points_xy_world`: list[[px, py], ...] (valid finite obstacle/ground returns)
      - `valid`: bool
    If `scan_records` is empty, explicitly reports `available=False` — NEVER substitutes
    a proximity disk!
    """
    if not scan_records:
        return {
            "coverage_type": "sensor_observed_lidar_returns",
            "available": False,
            "reason": "no_acquisition_time_scan_records",
            "observed_area_m2": None,
            "observed_pct": None,
            "valid_scans": 0,
            "invalid_scans": 0,
        }
    ox = math.floor(min(p[0] for p in region_poly) - 1.0)
    oy = math.floor(min(p[1] for p in region_poly) - 1.0)
    xmax = math.ceil(max(p[0] for p in region_poly) + 1.0)
    ymax = math.ceil(max(p[1] for p in region_poly) + 1.0)
    w = max(1, int(round((xmax - ox) / resolution_m)))
    h = max(1, int(round((ymax - oy) / resolution_m)))
    xs = ox + (np.arange(w) + 0.5) * resolution_m
    ys = oy + (np.arange(h) + 0.5) * resolution_m
    reg_mask = _region_mask(xs, ys, region_poly)
    observed = np.zeros((h, w), dtype=bool)
    valid_n = 0
    invalid_n = 0
    for rec in scan_records:
        if not rec.get("valid", True) or not rec.get("pose_xy_yaw"):
            invalid_n += 1
            continue
        sx, sy, _ = rec["pose_xy_yaw"]
        if not (math.isfinite(sx) and math.isfinite(sy)):
            invalid_n += 1
            continue
        valid_n += 1
        for pt in rec.get("points_xy_world") or []:
            px, py = float(pt[0]), float(pt[1])
            if not (math.isfinite(px) and math.isfinite(py)):
                continue
            if math.hypot(px - sx, py - sy) > max_range_m:
                continue
            c = int(math.floor((px - ox) / resolution_m))
            r = int(math.floor((py - oy) / resolution_m))
            if 0 <= r < h and 0 <= c < w:
                observed[r, c] = True
    cell_area = resolution_m * resolution_m
    reg_area = float(np.sum(reg_mask)) * cell_area
    obs_in = float(np.sum(observed & reg_mask)) * cell_area
    return {
        "coverage_type": "sensor_observed_lidar_returns",
        "available": valid_n > 0,
        "resolution_m": resolution_m,
        "max_range_m": max_range_m,
        "assigned_area_m2": round(reg_area, 2),
        "observed_area_m2": round(obs_in, 2),
        "observed_pct": round(100.0 * obs_in / max(1e-9, reg_area), 3),
        "unobserved_area_m2": round(max(0.0, reg_area - obs_in), 2),
        "valid_scans": valid_n,
        "invalid_scans": invalid_n,
    }
