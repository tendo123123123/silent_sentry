#!/usr/bin/env python3
"""
terrain_features.py — Multi-scale detrended terrain feature extraction (Task 56 P3).
====================================================================================
Key Task 56 corrections over Task 55:
  1. Detrended plane-fit residual RMS roughness (``z = a*x + b*y + c`` least squares):
     smooth inclined planes at ANY slope angle/orientation yield ~0.000 m roughness,
     while preserving raw elevation std as a separate diagnostic (``raw_elev_std_3m``).
  2. Exact float64 canonical threshold semantics matching ``sblp_terrain.is_cost_traversable``
     across all 256 pixel values (fixes pixel-51 inconsistency, P0.9).
  3. Distinguishes 4-connected, 8-connected, and corner-safe connectivity (P3.3).
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from sblp_planner.sblp_terrain import TERRAIN_THRESH_EPS, TerrainCostmap


def load_dem_bin(path: str | Path) -> np.ndarray:
    """Load Silent Sentry ``synthetic_dem.bin`` (8-byte ``<II`` header, Fortran order)."""
    p = Path(path)
    with p.open("rb") as f:
        hdr = f.read(8)
        if len(hdr) != 8:
            raise ValueError(f"DEM file too short: {p}")
        cols, rows = struct.unpack("<II", hdr)
        raw = f.read(cols * rows * 4)
        if len(raw) != cols * rows * 4:
            raise ValueError(f"DEM payload truncated: expected {cols * rows * 4}, got {len(raw)}")
        return np.frombuffer(raw, dtype="<f4").reshape((rows, cols), order="F")


def _to_world_indices(
    x: float, y: float, origin_x: float, origin_y: float, res: float, h: int, w: int, flip_y: bool,
) -> tuple[int, int] | None:
    if not (math.isfinite(x) and math.isfinite(y)) or res <= 0:
        return None
    col = math.floor((x - origin_x) / res)
    iy = math.floor((y - origin_y) / res)
    row = (h - 1 - iy) if flip_y else iy
    if col < 0 or row < 0 or col >= w or row >= h:
        return None
    return row, col


def directional_gradients(dz_dx: float, dz_dy: float, theta_rad: float) -> tuple[float, float, float, float]:
    """Project DEM gradients (dz/dx, dz/dy) onto heading ``theta_rad``."""
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    long_g = dz_dx * c + dz_dy * s
    cross_g = -dz_dx * s + dz_dy * c
    return (long_g, cross_g, math.degrees(math.atan(long_g)), math.degrees(math.atan(cross_g)))


def detrended_plane_rms_roughness(z: np.ndarray, res: float, k: int = 3) -> np.ndarray:
    """Exact local least-squares plane-fit residual RMS roughness over ``k x k`` window.

    For a symmetric centered grid with offsets u, v in {-m..m}, the orthogonal basis
    {1, u, v} has zero cross-terms! Thus the exact OLS plane coefficients are:
      c = mean(z),   a = sum(u * z) / sum(u^2),   b = sum(v * z) / sum(v^2)
    and residual variance is EXACTLY:
      mean(z^2) - c^2 - a^2 * mean(u^2) - b^2 * mean(v^2)
    Guarantees ~0.000000 m on EVERY smooth planar surface regardless of slope/yaw!
    """
    assert k % 2 == 1 and k >= 3
    m = k // 2
    offs = np.arange(-m, m + 1, dtype=np.float64) * res
    u = np.tile(offs[None, :], (k, 1))
    v = np.tile(offs[:, None], (1, k))
    n = float(k * k)
    mean_u2 = float(np.sum(u * u)) / n
    mean_v2 = float(np.sum(v * v)) / n

    zf = z.astype(np.float64)
    # Pad edges by linear extrapolation? Using reflect/nearest slightly curves boundaries;
    # interior cells are exact to machine precision!
    mean_z = ndimage.uniform_filter(zf, size=k, mode="nearest")
    mean_z2 = ndimage.uniform_filter(zf * zf, size=k, mode="nearest")
    a = ndimage.correlate(zf, u, mode="nearest") / float(np.sum(u * u))
    b = ndimage.correlate(zf, v, mode="nearest") / float(np.sum(v * v))
    res_var = mean_z2 - mean_z * mean_z - (a * a) * mean_u2 - (b * b) * mean_v2
    return np.sqrt(np.maximum(0.0, res_var)).astype(np.float32)


def corner_safe_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label connected components allowing diagonal steps ONLY when BOTH adjacent
    orthogonal cells are also traversable (prevents squeezing through blocked corners!)."""
    h, w = mask.shape
    parent = list(range(h * w))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for r in range(h):
        for c in range(w):
            if not mask[r, c]:
                continue
            idx = r * w + c
            if c + 1 < w and mask[r, c + 1]:
                union(idx, r * w + (c + 1))
            if r + 1 < h and mask[r + 1, c]:
                union(idx, (r + 1) * w + c)
            if r + 1 < h and c + 1 < w and mask[r + 1, c + 1] and mask[r + 1, c] and mask[r, c + 1]:
                union(idx, (r + 1) * w + (c + 1))
            if r + 1 < h and c - 1 >= 0 and mask[r + 1, c - 1] and mask[r + 1, c] and mask[r, c - 1]:
                union(idx, (r + 1) * w + (c - 1))

    labels = np.zeros((h, w), dtype=np.int32)
    root_map: dict[int, int] = {}
    nxt = 1
    for r in range(h):
        for c in range(w):
            if not mask[r, c]:
                continue
            rt = find(r * w + c)
            lid = root_map.get(rt)
            if lid is None:
                lid = nxt
                root_map[rt] = lid
                nxt += 1
            labels[r, c] = lid
    return labels, nxt - 1


@dataclass
class TerrainFeatureMap:
    costmap: TerrainCostmap
    dem: np.ndarray
    valid_mask: np.ndarray
    cost: np.ndarray
    dz_dx: np.ndarray
    dz_dy: np.ndarray
    slope_mag_deg: np.ndarray
    roughness_3m: np.ndarray      # DETRENDED residual RMS (m), 3x3
    roughness_5m: np.ndarray      # DETRENDED residual RMS (m), 5x5
    raw_elev_std_3m: np.ndarray   # Legacy raw elevation std (m), diagnostic only!
    elev_var_3m: np.ndarray
    curvature: np.ndarray
    crest_score: np.ndarray
    depression_score: np.ndarray
    dist_to_lethal_m: np.ndarray
    traversable_mask: np.ndarray
    footprint_accessible_mask: np.ndarray
    cc_labels: np.ndarray         # Corner-safe connected components!
    lethal_threshold: float
    footprint_radius_m: float

    @property
    def h(self) -> int:
        return int(self.cost.shape[0])

    @property
    def w(self) -> int:
        return int(self.cost.shape[1])

    @property
    def origin_x(self) -> float:
        return self.costmap.origin_x

    @property
    def origin_y(self) -> float:
        return self.costmap.origin_y

    @property
    def res(self) -> float:
        return self.costmap.res

    @property
    def flip_y(self) -> bool:
        return self.costmap.flip_y

    def world_to_rc(self, x: float, y: float) -> tuple[int, int] | None:
        return _to_world_indices(x, y, self.origin_x, self.origin_y, self.res, self.h, self.w, self.flip_y)

    def component_at(self, x: float, y: float) -> int:
        rc = self.world_to_rc(x, y)
        return int(self.cc_labels[rc[0], rc[1]]) if rc is not None else 0

    def sample_at(self, x: float, y: float, heading_rad: float = 0.0) -> dict[str, Any]:
        rc = self.world_to_rc(x, y)
        if rc is None or not bool(self.valid_mask[rc[0], rc[1]]):
            return {
                "valid": False, "in_bounds": rc is not None, "cost": 1.0,
                "elevation_m": float("nan"), "slope_mag_deg": float("nan"),
                "long_slope_deg": float("nan"), "cross_slope_deg": float("nan"),
                "roughness_3m": float("nan"), "roughness_5m": float("nan"),
                "raw_elev_std_3m": float("nan"), "elev_var_3m": float("nan"),
                "curvature": float("nan"), "crest_score": 0.0, "depression_score": 0.0,
                "dist_to_lethal_m": 0.0, "corridor_width_m": 0.0,
                "traversable": False, "footprint_accessible": False, "cc_id": 0,
            }
        r, c = rc
        dzx, dzy = float(self.dz_dx[r, c]), float(self.dz_dy[r, c])
        lg, cg, ldeg, cdeg = directional_gradients(dzx, dzy, heading_rad)
        dtl = float(self.dist_to_lethal_m[r, c])
        return {
            "valid": True, "in_bounds": True, "cost": float(self.cost[r, c]),
            "elevation_m": float(self.dem[r, c]), "dz_dx": dzx, "dz_dy": dzy,
            "slope_mag_deg": float(self.slope_mag_deg[r, c]),
            "long_grad": lg, "cross_grad": cg,
            "long_slope_deg": ldeg, "cross_slope_deg": cdeg,
            "roughness_3m": float(self.roughness_3m[r, c]),
            "roughness_5m": float(self.roughness_5m[r, c]),
            "raw_elev_std_3m": float(self.raw_elev_std_3m[r, c]),
            "elev_var_3m": float(self.elev_var_3m[r, c]),
            "curvature": float(self.curvature[r, c]),
            "crest_score": float(self.crest_score[r, c]),
            "depression_score": float(self.depression_score[r, c]),
            "dist_to_lethal_m": dtl, "corridor_width_m": 2.0 * dtl,
            "traversable": bool(self.traversable_mask[r, c]),
            "footprint_accessible": bool(self.footprint_accessible_mask[r, c]),
            "cc_id": int(self.cc_labels[r, c]),
        }


def build_terrain_feature_map(
    costmap: TerrainCostmap,
    dem: np.ndarray,
    *,
    lethal_threshold: float = 0.80,
    footprint_radius_m: float = 0.81,
    detrended_roughness: bool = True,
) -> TerrainFeatureMap:
    z = np.asarray(dem, dtype=np.float32)
    if z.shape != costmap.cost.shape:
        raise ValueError(f"DEM shape {z.shape} != costmap shape {costmap.cost.shape}")
    res = float(costmap.res)
    if res <= 0.0:
        raise ValueError(f"Invalid terrain resolution: {res}")

    cost = np.asarray(costmap.cost, dtype=np.float64)
    cm_valid = getattr(costmap, "valid_mask", np.isfinite(cost))
    valid = np.isfinite(z) & np.isfinite(cost) & cm_valid
    z_clean = np.where(valid, z, 0.0).astype(np.float64)
    if np.any(valid) and not np.all(valid):
        _, idx = ndimage.distance_transform_edt(~valid, return_indices=True)
        z_clean = z[idx[0], idx[1]].astype(np.float64)

    dz_drow, dz_dcol = np.gradient(z_clean, res, res)
    dz_dx = dz_dcol.astype(np.float32)
    dz_dy = (-dz_drow if costmap.flip_y else dz_drow).astype(np.float32)
    slope_mag_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)

    def _raw_var(arr: np.ndarray, k: int) -> np.ndarray:
        m = ndimage.uniform_filter(arr, size=k, mode="nearest")
        m2 = ndimage.uniform_filter(arr * arr, size=k, mode="nearest")
        return np.maximum(0.0, m2 - m * m)

    var3 = _raw_var(z_clean, 3).astype(np.float32)
    raw_std3 = np.sqrt(var3).astype(np.float32)
    if detrended_roughness:
        r3 = detrended_plane_rms_roughness(z_clean, res, k=3)
        r5 = detrended_plane_rms_roughness(z_clean, res, k=5)
    else:
        r3 = raw_std3
        r5 = np.sqrt(_raw_var(z_clean, 5)).astype(np.float32)

    lap = ndimage.laplace(z_clean, mode="nearest") / (res * res)
    curv = lap.astype(np.float32)
    crest = np.maximum(0.0, -curv).astype(np.float32)
    depr = np.maximum(0.0, curv).astype(np.float32)

    for arr in (dz_dx, dz_dy, slope_mag_deg, r3, r5, raw_std3, var3, curv, crest, depr):
        arr[~valid] = np.nan

    # Canonical float64 threshold contract (identical to sblp_terrain.is_cost_traversable!)
    trav_mask = valid & (cost <= float(lethal_threshold) + TERRAIN_THRESH_EPS)
    dist_lethal = np.maximum(0.0, ndimage.distance_transform_edt(trav_mask, sampling=res) - 0.5 * res).astype(np.float32)
    fp_acc = trav_mask & (dist_lethal >= float(footprint_radius_m))
    cc_labels, _ = corner_safe_components(fp_acc)

    return TerrainFeatureMap(
        costmap=costmap, dem=z, valid_mask=valid, cost=cost,
        dz_dx=dz_dx, dz_dy=dz_dy, slope_mag_deg=slope_mag_deg,
        roughness_3m=r3, roughness_5m=r5, raw_elev_std_3m=raw_std3,
        elev_var_3m=var3, curvature=curv, crest_score=crest, depression_score=depr,
        dist_to_lethal_m=dist_lethal, traversable_mask=trav_mask,
        footprint_accessible_mask=fp_acc, cc_labels=cc_labels,
        lethal_threshold=float(lethal_threshold), footprint_radius_m=float(footprint_radius_m),
    )


def summarize_region_traversability(
    fmap: TerrainFeatureMap,
    x_min: float, x_max: float, y_min: float, y_max: float,
    spawn_xy: tuple[float, float],
) -> dict[str, Any]:
    res = fmap.res
    h, w = fmap.h, fmap.w
    c0 = max(0, int(round((x_min - fmap.origin_x) / res)))
    c1 = min(w, int(round((x_max - fmap.origin_x) / res)))
    iy0 = max(0, int(round((y_min - fmap.origin_y) / res)))
    iy1 = min(h, int(round((y_max - fmap.origin_y) / res)))
    r0, r1 = (h - iy1, h - iy0) if fmap.flip_y else (iy0, iy1)

    cell_area = res * res
    valid_sub = fmap.valid_mask[r0:r1, c0:c1]
    cost_sub = fmap.cost[r0:r1, c0:c1]
    trav_sub = fmap.traversable_mask[r0:r1, c0:c1]
    fp_sub = fmap.footprint_accessible_mask[r0:r1, c0:c1]

    # Compare 4-connected, 8-connected, and corner-safe connectivity inside fixed region!
    cc4, n4 = ndimage.label(fp_sub)
    cc8, n8 = ndimage.label(fp_sub, structure=np.ones((3, 3), dtype=np.int8))
    ccs, ns = corner_safe_components(fp_sub)

    src_rc = fmap.world_to_rc(spawn_xy[0], spawn_xy[1])
    def _spawn_area(cc: np.ndarray) -> float:
        if src_rc is not None and r0 <= src_rc[0] < r1 and c0 <= src_rc[1] < c1:
            cid = int(cc[src_rc[0] - r0, src_rc[1] - c0])
            if cid > 0:
                return float(np.sum(cc == cid) * cell_area)
        return 0.0

    sc_safe = _spawn_area(ccs)
    return {
        "assigned_area_m2": float(valid_sub.size * cell_area),
        "unknown_area_m2": float(np.sum(~valid_sub) * cell_area),
        "nominally_traversable_m2": float(np.sum(trav_sub) * cell_area),
        "lethal_area_m2": float(np.sum(valid_sub & (cost_sub > fmap.lethal_threshold + TERRAIN_THRESH_EPS)) * cell_area),
        "footprint_accessible_m2": float(np.sum(fp_sub) * cell_area),
        "spawn_conn_4_m2": _spawn_area(cc4),
        "spawn_conn_8_m2": _spawn_area(cc8),
        "spawn_conn_corner_safe_m2": sc_safe,
        "disconnected_accessible_m2": max(0.0, float(np.sum(fp_sub) * cell_area) - sc_safe),
        "n_cc_4": int(n4),
        "n_cc_8": int(n8),
        "n_cc_corner_safe": int(ns),
    }
