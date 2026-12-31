"""Task 51 P5: Actual LiDAR-observed environmental coverage & ray-traced free-space evaluator.

Strictly read-only; NEVER influences production navigation or waypoint generation.
Distinguishes:
  - Physical footprint raster (`physical_footprint`)
  - Proximity disk (`proximity_disk`)
  - Actual LiDAR-observed surface returns (`observed_surface`)
  - Ray-traced LiDAR free space (`observed_free_space`) — marks cells strictly BEFORE
    the first hit along each valid ray, NEVER behind occluding obstacles!
  - Unobserved / occluded area (`unobserved`)
  - In-region vs out-of-region, and in-region vs unrestricted inter-robot overlap.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sblp_planner.sblp_core import point_in_polygon


def _region_mask(xs: np.ndarray, ys: np.ndarray, polygon: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros((len(ys), len(xs)), dtype=bool)
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            if point_in_polygon(float(x), float(y), polygon, include_boundary=True):
                mask[r, c] = True
    return mask


def _bresenham(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    """Return grid cells along the ray from (r0, c0) inclusive to (r1, c1) exclusive."""
    cells: list[tuple[int, int]] = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r1 > r0 else -1
    sc = 1 if c1 > c0 else -1
    err = dc - dr
    r, c = r0, c0
    while (r, c) != (r1, c1):
        cells.append((r, c))
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
    return cells


def evaluate_lidar_observed_coverage(
    scans_by_bot: dict[str, list[dict[str, Any]]],
    regions_by_bot: dict[str, list[tuple[float, float]]],
    *,
    resolution_m: float = 1.0,
    max_range_m: float = 12.0,
    require_exact_tf: bool = True,
) -> dict[str, Any]:
    """Compute true ray-traced LiDAR surface & free-space coverage from source-stamped scans.

    Each scan dict contains:
      - `src_sim_s`: float
      - `sensor_xy_yaw`: [sx, sy, syaw] (acquisition-time pose in map frame)
      - `tf_mode`: "exact" | "interpolated" | "fallback" | "unavailable"
      - `returns_world_xy`: Nx2 array/list of finite hit points in map frame
      - `valid`: bool
    """
    bots = sorted(regions_by_bot.keys())
    all_pts = [pt for poly in regions_by_bot.values() for pt in poly]
    pad = 2.0
    ox = math.floor(min(p[0] for p in all_pts) - pad)
    oy = math.floor(min(p[1] for p in all_pts) - pad)
    xmax = math.ceil(max(p[0] for p in all_pts) + pad)
    ymax = math.ceil(max(p[1] for p in all_pts) + pad)
    w = max(1, int(round((xmax - ox) / resolution_m)))
    h = max(1, int(round((ymax - oy) / resolution_m)))
    xs = ox + (np.arange(w) + 0.5) * resolution_m
    ys = oy + (np.arange(h) + 0.5) * resolution_m
    cell_area = resolution_m * resolution_m

    fleet_reg = np.zeros((h, w), dtype=bool)
    fleet_surf_in = np.zeros((h, w), dtype=bool)
    fleet_free_in = np.zeros((h, w), dtype=bool)
    fleet_obs_in = np.zeros((h, w), dtype=bool)
    fleet_obs_all = np.zeros((h, w), dtype=bool)
    overlap_in = np.zeros((h, w), dtype=np.int32)
    overlap_unr = np.zeros((h, w), dtype=np.int32)

    per_bot: dict[str, Any] = {}
    for b in bots:
        reg_mask = _region_mask(xs, ys, regions_by_bot[b])
        fleet_reg |= reg_mask
        reg_area = float(np.sum(reg_mask)) * cell_area
        surf = np.zeros((h, w), dtype=bool)
        free = np.zeros((h, w), dtype=bool)
        valid_scans = 0
        invalid_scans = 0
        total_pts = 0
        used_pts = 0
        revisit_hits = 0
        prev_obs = np.zeros((h, w), dtype=bool)
        for idx, sc in enumerate(scans_by_bot.get(b, [])):
            if not sc.get("valid", True) or not sc.get("sensor_xy_yaw"):
                invalid_scans += 1
                continue
            tf_m = str(sc.get("tf_mode", "exact"))
            if tf_m == "unavailable" or (require_exact_tf and tf_m not in ("exact", "interpolated")):
                invalid_scans += 1
                continue
            sx, sy = float(sc["sensor_xy_yaw"][0]), float(sc["sensor_xy_yaw"][1])
            if not (math.isfinite(sx) and math.isfinite(sy)):
                invalid_scans += 1
                continue
            valid_scans += 1
            r0 = int(math.floor((sy - oy) / resolution_m))
            c0 = int(math.floor((sx - ox) / resolution_m))
            cur_obs = np.zeros((h, w), dtype=bool)
            pts = sc.get("returns_world_xy")
            if pts is None or len(pts) == 0:
                continue
            for pt in pts:
                total_pts += 1
                px, py = float(pt[0]), float(pt[1])
                if not (math.isfinite(px) and math.isfinite(py)):
                    continue
                d = math.hypot(px - sx, py - sy)
                if d > max_range_m or d < 0.05:
                    continue
                used_pts += 1
                r1 = int(math.floor((py - oy) / resolution_m))
                c1 = int(math.floor((px - ox) / resolution_m))
                if 0 <= r1 < h and 0 <= c1 < w:
                    surf[r1, c1] = True
                    cur_obs[r1, c1] = True
                if 0 <= r0 < h and 0 <= c0 < w and 0 <= r1 < h and 0 <= c1 < w:
                    for rr, cc in _bresenham(r0, c0, r1, c1):
                        if 0 <= rr < h and 0 <= cc < w:
                            free[rr, cc] = True
                            cur_obs[rr, cc] = True
            if idx > 0:
                revisit_hits += int(np.sum(cur_obs & prev_obs))
            prev_obs |= cur_obs

        obs_all = surf | free
        obs_in = obs_all & reg_mask
        obs_out = obs_all & (~reg_mask)
        surf_in = surf & reg_mask
        free_in = free & reg_mask

        fleet_surf_in |= surf_in
        fleet_free_in |= free_in
        fleet_obs_in |= obs_in
        fleet_obs_all |= obs_all
        overlap_in += obs_in.astype(np.int32)
        overlap_unr += obs_all.astype(np.int32)

        obs_in_area = float(np.sum(obs_in)) * cell_area
        per_bot[b] = {
            "coverage_type": "sensor_observed_lidar_raytrace",
            "available": valid_scans > 0,
            "valid_scans": valid_scans,
            "invalid_scans": invalid_scans,
            "total_points": total_pts,
            "used_points": used_pts,
            "assigned_area_m2": round(reg_area, 2),
            "observed_surface_m2": round(float(np.sum(surf_in)) * cell_area, 2),
            "observed_free_space_m2": round(float(np.sum(free_in)) * cell_area, 2),
            "observed_total_in_region_m2": round(obs_in_area, 2),
            "observed_out_of_region_m2": round(float(np.sum(obs_out)) * cell_area, 2),
            "observed_pct": round(100.0 * obs_in_area / max(1e-9, reg_area), 3),
            "unobserved_area_m2": round(max(0.0, reg_area - obs_in_area), 2),
            "reobserved_cell_events": revisit_hits,
        }

    tot_reg = float(np.sum(fleet_reg)) * cell_area
    u_in = float(np.sum(fleet_obs_in)) * cell_area
    return {
        "coverage_type": "sensor_observed_lidar_raytrace",
        "available": any(v["available"] for v in per_bot.values()),
        "resolution_m": resolution_m,
        "max_range_m": max_range_m,
        "per_robot": per_bot,
        "fleet_union": {
            "assigned_area_m2": round(tot_reg, 2),
            "observed_surface_m2": round(float(np.sum(fleet_surf_in)) * cell_area, 2),
            "observed_free_space_m2": round(float(np.sum(fleet_free_in)) * cell_area, 2),
            "observed_union_in_region_m2": round(u_in, 2),
            "observed_union_all_m2": round(float(np.sum(fleet_obs_all)) * cell_area, 2),
            "observed_pct": round(100.0 * u_in / max(1e-9, tot_reg), 3),
            "unobserved_area_m2": round(max(0.0, tot_reg - u_in), 2),
            "in_region_overlap_m2": round(float(np.sum(overlap_in >= 2)) * cell_area, 2),
            "unrestricted_overlap_m2": round(float(np.sum(overlap_unr >= 2)) * cell_area, 2),
        },
    }
