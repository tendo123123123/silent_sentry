#!/usr/bin/env python3
"""
terrain_features.py — Multi-scale terrain feature extraction for TA-SBLP.
=========================================================================
Computes georeferenced terrain features from the production-authorized DEM
(synthetic_dem.bin) and traversability costmap (continuous_planner_map.pgm).

Coordinate convention (matches TerrainCostmap & continuous_planner_map.pgm):
  - Grid shape: (H, W) with row 0 at max map Y when ``flip_y=True``.
  - Cell (row, col) covers world box:
      x in [origin_x + col * res, origin_x + (col + 1) * res]
      y in [origin_y + iy * res,  origin_y + (iy + 1) * res]
    where iy = (H - 1 - row) if flip_y else row.
  - Gradients dz/dx (eastward), dz/dy (northward) are in meters/meter (dimensionless).
  - Non-finite DEM or costmap entries are preserved explicitly via ``valid_mask`` and
    NEVER silently treated as free/zero-cost terrain.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from sblp_planner.sblp_terrain import TerrainCostmap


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
    """Project DEM gradients (dz/dx, dz/dy) onto heading ``theta_rad``.

    Returns:
      (long_grad, cross_grad, long_slope_deg, cross_slope_deg)
    where positive ``long_grad`` is uphill along ``theta_rad``.
    """
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    long_g = dz_dx * c + dz_dy * s
    cross_g = -dz_dx * s + dz_dy * c
    return (
        long_g,
        cross_g,
        math.degrees(math.atan(long_g)),
        math.degrees(math.atan(cross_g)),
    )


@dataclass
class TerrainFeatureMap:
    """Precomputed multi-scale terrain feature grids aligned to world coordinates."""
    costmap: TerrainCostmap
    dem: np.ndarray            # (H, W) float32 elevation (m)
    valid_mask: np.ndarray     # (H, W) bool (both DEM & cost finite)
    cost: np.ndarray           # (H, W) float32 [0..1] (1=lethal; invalid=1)
    dz_dx: np.ndarray          # (H, W) float32
    dz_dy: np.ndarray          # (H, W) float32
    slope_mag_deg: np.ndarray  # (H, W) float32
    roughness_3m: np.ndarray   # (H, W) float32 local elevation std (m), ~3x3 window
    roughness_5m: np.ndarray   # (H, W) float32 local elevation std (m), ~5x5 window
    elev_var_3m: np.ndarray    # (H, W) float32 local elevation variance (m^2)
    curvature: np.ndarray      # (H, W) float32 Laplacian curvature (1/m; <0 crest, >0 depression)
    crest_score: np.ndarray    # (H, W) float32 >= 0
    depression_score: np.ndarray  # (H, W) float32 >= 0
    dist_to_lethal_m: np.ndarray  # (H, W) float32 EDT distance to lethal/invalid cell (m)
    traversable_mask: np.ndarray  # (H, W) bool (valid & cost <= lethal_threshold)
    footprint_accessible_mask: np.ndarray  # (H, W) bool (dist_to_lethal >= min_radius_m)
    cc_labels: np.ndarray      # (H, W) int32 connected components of footprint_accessible_mask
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
        if rc is None:
            return 0
        return int(self.cc_labels[rc[0], rc[1]])

    def sample_at(self, x: float, y: float, heading_rad: float = 0.0) -> dict[str, Any]:
        rc = self.world_to_rc(x, y)
        if rc is None:
            return {
                "valid": False, "in_bounds": False, "cost": 1.0,
                "elevation_m": float("nan"), "slope_mag_deg": float("nan"),
                "long_slope_deg": float("nan"), "cross_slope_deg": float("nan"),
                "roughness_3m": float("nan"), "roughness_5m": float("nan"),
                "elev_var_3m": float("nan"), "curvature": float("nan"),
                "crest_score": 0.0, "depression_score": 0.0,
                "dist_to_lethal_m": 0.0, "corridor_width_m": 0.0,
                "traversable": False, "footprint_accessible": False, "cc_id": 0,
            }
        r, c = rc
        if not bool(self.valid_mask[r, c]):
            return {
                "valid": False, "in_bounds": True, "cost": 1.0,
                "elevation_m": float("nan"), "slope_mag_deg": float("nan"),
                "long_slope_deg": float("nan"), "cross_slope_deg": float("nan"),
                "roughness_3m": float("nan"), "roughness_5m": float("nan"),
                "elev_var_3m": float("nan"), "curvature": float("nan"),
                "crest_score": 0.0, "depression_score": 0.0,
                "dist_to_lethal_m": 0.0, "corridor_width_m": 0.0,
                "traversable": False, "footprint_accessible": False, "cc_id": 0,
            }
        dzx = float(self.dz_dx[r, c])
        dzy = float(self.dz_dy[r, c])
        lg, cg, ldeg, cdeg = directional_gradients(dzx, dzy, heading_rad)
        dtl = float(self.dist_to_lethal_m[r, c])
        return {
            "valid": True, "in_bounds": True,
            "cost": float(self.cost[r, c]),
            "elevation_m": float(self.dem[r, c]),
            "dz_dx": dzx, "dz_dy": dzy,
            "slope_mag_deg": float(self.slope_mag_deg[r, c]),
            "long_grad": lg, "cross_grad": cg,
            "long_slope_deg": ldeg, "cross_slope_deg": cdeg,
            "roughness_3m": float(self.roughness_3m[r, c]),
            "roughness_5m": float(self.roughness_5m[r, c]),
            "elev_var_3m": float(self.elev_var_3m[r, c]),
            "curvature": float(self.curvature[r, c]),
            "crest_score": float(self.crest_score[r, c]),
            "depression_score": float(self.depression_score[r, c]),
            "dist_to_lethal_m": dtl,
            "corridor_width_m": 2.0 * dtl,
            "traversable": bool(self.traversable_mask[r, c]),
            "footprint_accessible": bool(self.footprint_accessible_mask[r, c]),
            "cc_id": int(self.cc_labels[r, c]),
        }


def build_terrain_feature_map(
    costmap: TerrainCostmap,
    dem: np.ndarray,
    *,
    lethal_threshold: float = 0.80,
    footprint_radius_m: float = 0.81,  # conservative circumradius of [-0.685,0.700]x[-0.405,0.405]
) -> TerrainFeatureMap:
    """Compute multi-scale terrain feature grids aligned with ``costmap``."""
    z = np.asarray(dem, dtype=np.float32)
    if z.shape != costmap.cost.shape:
        raise ValueError(f"DEM shape {z.shape} != costmap shape {costmap.cost.shape}")
    res = float(costmap.res)
    if res <= 0.0:
        raise ValueError(f"Invalid terrain resolution: {res}")

    cost = np.asarray(costmap.cost, dtype=np.float32)
    valid = np.isfinite(z) & np.isfinite(cost)
    # Fill NaNs ONLY for neighborhood derivative computation, then re-mask invalid!
    z_clean = np.where(valid, z, 0.0).astype(np.float64)
    if np.any(valid) and not np.all(valid):
        # Nearest-neighbor fill prevents artificial cliffs at NaN borders during stencil diffs
        _, idx = ndimage.distance_transform_edt(~valid, return_indices=True)
        z_clean = z[idx[0], idx[1]].astype(np.float64)

    # Central finite differences in world coordinates (east +x, north +y)
    # Note: with flip_y=True, row decreases as world y increases!
    dz_drow, dz_dcol = np.gradient(z_clean, res, res)
    dz_dx = dz_dcol.astype(np.float32)
    dz_dy = (-dz_drow if costmap.flip_y else dz_drow).astype(np.float32)
    slope_mag_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)

    # Local elevation variance & std (roughness) at 3x3 (~3 m) and 5x5 (~5 m) scales
    def _local_var(arr: np.ndarray, k: int) -> np.ndarray:
        m = ndimage.uniform_filter(arr, size=k, mode="nearest")
        m2 = ndimage.uniform_filter(arr * arr, size=k, mode="nearest")
        return np.maximum(0.0, m2 - m * m)

    var3 = _local_var(z_clean, 3).astype(np.float32)
    var5 = _local_var(z_clean, 5).astype(np.float32)
    r3 = np.sqrt(var3).astype(np.float32)
    r5 = np.sqrt(var5).astype(np.float32)

    # Discrete Laplacian curvature (negative = convex crest, positive = concave depression)
    lap = ndimage.laplace(z_clean, mode="nearest") / (res * res)
    curv = lap.astype(np.float32)
    crest = np.maximum(0.0, -curv).astype(np.float32)
    depr = np.maximum(0.0, curv).astype(np.float32)

    # Zero/mask invalid entries explicitly
    for arr in (dz_dx, dz_dy, slope_mag_deg, r3, r5, var3, curv, crest, depr):
        arr[~valid] = np.nan

    # Traversability & EDT clearance (invalid cells are conservatively treated as lethal/blocked!)
    trav_mask = valid & (cost <= float(lethal_threshold))
    # Subtract 0.5*res to convert center-to-center EDT into conservative cell-center-to-lethal-EDGE clearance!
    dist_lethal = np.maximum(0.0, ndimage.distance_transform_edt(trav_mask, sampling=res) - 0.5 * res).astype(np.float32)
    fp_acc = trav_mask & (dist_lethal >= float(footprint_radius_m))
    # 8-connectivity matches diagonal traversal capability
    cc_labels, _n_cc = ndimage.label(fp_acc, structure=np.ones((3, 3), dtype=np.int8))

    return TerrainFeatureMap(
        costmap=costmap,
        dem=z,
        valid_mask=valid,
        cost=cost,
        dz_dx=dz_dx,
        dz_dy=dz_dy,
        slope_mag_deg=slope_mag_deg,
        roughness_3m=r3,
        roughness_5m=r5,
        elev_var_3m=var3,
        curvature=curv,
        crest_score=crest,
        depression_score=depr,
        dist_to_lethal_m=dist_lethal,
        traversable_mask=trav_mask,
        footprint_accessible_mask=fp_acc,
        cc_labels=cc_labels.astype(np.int32),
        lethal_threshold=float(lethal_threshold),
        footprint_radius_m=float(footprint_radius_m),
    )


def summarize_region_traversability(
    fmap: TerrainFeatureMap,
    x_min: float, x_max: float, y_min: float, y_max: float,
    spawn_xy: tuple[float, float],
) -> dict[str, Any]:
    """Compute whole-region area accounting, footprint accessibility, and spawn connectivity."""
    res = fmap.res
    h, w = fmap.h, fmap.w
    c0 = max(0, int(round((x_min - fmap.origin_x) / res)))
    c1 = min(w, int(round((x_max - fmap.origin_x) / res)))
    iy0 = max(0, int(round((y_min - fmap.origin_y) / res)))
    iy1 = min(h, int(round((y_max - fmap.origin_y) / res)))
    if fmap.flip_y:
        r0, r1 = h - iy1, h - iy0
    else:
        r0, r1 = iy0, iy1

    cell_area = res * res
    valid_sub = fmap.valid_mask[r0:r1, c0:c1]
    cost_sub = fmap.cost[r0:r1, c0:c1]
    trav_sub = fmap.traversable_mask[r0:r1, c0:c1]
    fp_sub = fmap.footprint_accessible_mask[r0:r1, c0:c1]
    slp_sub = fmap.slope_mag_deg[r0:r1, c0:c1]

    # Connected components strictly WITHIN this fixed region polygon!
    reg_cc, n_reg_cc = ndimage.label(fp_sub, structure=np.ones((3, 3), dtype=np.int8))
    src_rc = fmap.world_to_rc(spawn_xy[0], spawn_xy[1])
    spawn_cc_id = 0
    if src_rc is not None and r0 <= src_rc[0] < r1 and c0 <= src_rc[1] < c1:
        spawn_cc_id = int(reg_cc[src_rc[0] - r0, src_rc[1] - c0])
    spawn_conn_area = float(np.sum(reg_cc == spawn_cc_id) * cell_area) if spawn_cc_id > 0 else 0.0

    # Component sizes sorted descending
    comp_sizes = []
    if n_reg_cc > 0:
        counts = np.bincount(reg_cc.ravel())[1:]
        comp_sizes = sorted([float(c * cell_area) for c in counts], reverse=True)

    unknown_area = float(np.sum(~valid_sub) * cell_area)
    lethal_area = float(np.sum(valid_sub & (cost_sub > fmap.lethal_threshold)) * cell_area)
    trav_area = float(np.sum(trav_sub) * cell_area)
    fp_area = float(np.sum(fp_sub) * cell_area)
    low_risk = float(np.sum(fp_sub & (slp_sub < 10.0)) * cell_area)
    mod_risk = float(np.sum(fp_sub & (slp_sub >= 10.0) & (slp_sub < 18.0)) * cell_area)
    high_risk = float(np.sum(fp_sub & (slp_sub >= 18.0)) * cell_area)

    return {
        "assigned_area_m2": float(valid_sub.size * cell_area),
        "unknown_area_m2": unknown_area,
        "nominally_traversable_m2": trav_area,
        "lethal_area_m2": lethal_area,
        "footprint_accessible_m2": fp_area,
        "spawn_connected_accessible_m2": spawn_conn_area,
        "disconnected_accessible_m2": max(0.0, fp_area - spawn_conn_area),
        "n_connected_components": int(n_reg_cc),
        "largest_component_m2": comp_sizes[0] if comp_sizes else 0.0,
        "top5_component_areas_m2": comp_sizes[:5],
        "low_risk_est_m2": low_risk,
        "moderate_risk_est_m2": mod_risk,
        "high_risk_est_m2": high_risk,
        "spawn_cc_id": spawn_cc_id,
    }
