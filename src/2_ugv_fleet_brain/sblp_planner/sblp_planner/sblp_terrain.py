#!/usr/bin/env python3
"""
sblp_terrain.py — Terrain traversability sampler for SBLP waypoint gating.
==========================================================================
Task 56 P0.9 / P3.2: Exact float64 / uint8 threshold contract.
Pixel 51 on a 0..255 raster satisfies (1 - 51/255) = 204/255 = 0.80 EXACTLY.
Computing cost in float64 with ``TH_EPS = 1e-9`` guarantees identical
classification across TerrainCostmap, TerrainFeatureMap, SBLPCore,
terrain_route_evaluator, and offline reports for ALL 256 pixel values (0..255).
"""
from __future__ import annotations

import math

import numpy as np

TERRAIN_THRESH_EPS = 1e-9


def is_cost_traversable(cost: float, threshold: float) -> bool:
    """Single canonical traversability predicate shared everywhere."""
    if not (math.isfinite(cost) and math.isfinite(threshold)):
        return False
    return float(cost) <= float(threshold) + TERRAIN_THRESH_EPS


class TerrainCostmap:
    """Samples the a-priori traversability raster.

    Raster row zero represents maximum map Y when ``flip_y=True``.
    """

    def __init__(self, grid: np.ndarray, origin_x: float, origin_y: float,
                 resolution: float, raw_is_traversable_high: bool = True,
                 flip_y: bool = True):
        g_raw = np.asarray(grid, dtype=np.float64)
        if g_raw.ndim != 2 or g_raw.size == 0 or not math.isfinite(resolution) or resolution <= 0:
            raise ValueError('Terrain raster must be a nonempty 2D grid with positive resolution')
        # Quantize finite 0..255 values cleanly in float64 to avoid float32 pixel-51 drift (0.8000000119)
        finite = np.isfinite(g_raw)
        g = np.clip(g_raw / 255.0, 0.0, 1.0)
        cost64 = (1.0 - g) if raw_is_traversable_high else g
        cost64[~finite] = 1.0
        self.cost = cost64.astype(np.float64)
        self.valid_mask = finite
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.res = float(resolution)
        self.flip_y = bool(flip_y)
        self.h, self.w = self.cost.shape

    def cost_at(self, x: float, y: float) -> float:
        """Nearest-cell terrain cost (float64) at world (x, y). Out-of-bounds = lethal (1.0)."""
        if not (math.isfinite(x) and math.isfinite(y)):
            return 1.0
        col = math.floor((x - self.origin_x) / self.res)
        iy = math.floor((y - self.origin_y) / self.res)
        row = (self.h - 1 - iy) if self.flip_y else iy
        if col < 0 or row < 0 or col >= self.w or row >= self.h:
            return 1.0
        return float(self.cost[row, col])


def _load_raster(path: str) -> np.ndarray | None:
    try:
        from osgeo import gdal  # type: ignore
        ds = gdal.Open(path)
        if ds is not None:
            return np.array(ds.GetRasterBand(1).ReadAsArray(), dtype=np.float64)
    except Exception:
        pass
    try:
        from PIL import Image  # type: ignore
        return np.array(Image.open(path), dtype=np.float64)
    except Exception:
        pass
    try:
        return np.load(path).astype(np.float64)
    except Exception:
        return None


def load_terrain_costmap(path: str, origin_x: float = 0.0, origin_y: float = 0.0,
                         resolution: float = 1.0,
                         raw_is_traversable_high: bool = True,
                         flip_y: bool = True) -> TerrainCostmap:
    """Load a costmap raster; fail explicitly if it cannot be read."""
    grid = _load_raster(path)
    if grid is None:
        raise ValueError(f'Cannot load terrain costmap: {path}')
    if grid.ndim == 3:
        grid = grid[:, :, 0]
    return TerrainCostmap(grid, origin_x, origin_y, resolution,
                          raw_is_traversable_high, flip_y)
