#!/usr/bin/env python3
"""
sblp_terrain.py — Terrain traversability sampler for SBLP waypoint gating.
==========================================================================
Loads the a-priori traversability raster and exposes ``cost_at(x, y) -> [0, 1]`` where
0 = fully traversable and 1 = lethal. SBLPCore uses this to reject Lévy
waypoints whose endpoint or sampled direct segment crosses impassable slopes.
This does not validate deviations made by the reactive APF controller.

Costmap convention (matches bot_navigation/maps/continuous_costmap):
    raw pixel 255 = traversable, 0 = lethal  ->  we invert & normalize to
    cost 0 (traversable) .. 1 (lethal).

Loading is dependency-tolerant: it tries GDAL, then Pillow, then a NumPy
``.npy``; failure is explicit so a missing map cannot bypass terrain gating.
"""
from __future__ import annotations

import math

import numpy as np


class TerrainCostmap:
    """Samples the a-priori traversability raster.

    Raster row zero represents maximum map Y, as in ROS map-server maps.
    Gazebo ground-truth heights recorded on 21 October 2026 agree with this
    orientation (0.07 m offset-adjusted residual versus 1.26 m unflipped).
    The active obstacle detector uses the same flip. TRN's separate unflipped
    DEM indexing remains a localization issue; do not mirror this raster to
    match it. See the repository audit handoff for the measurement details.
    """

    def __init__(self, grid: np.ndarray, origin_x: float, origin_y: float,
                 resolution: float, raw_is_traversable_high: bool = True,
                 flip_y: bool = True):
        # Normalize to cost in [0,1], 1 = lethal.
        g = np.asarray(grid, dtype=np.float32)
        if g.ndim != 2 or g.size == 0 or resolution <= 0:
            raise ValueError('Terrain raster must be a nonempty 2D grid with positive resolution')
        # The file convention is fixed 0..255, not per-file contrast scaling.
        # In particular, a uniform white map is entirely traversable.
        g = np.clip(g / 255.0, 0.0, 1.0)
        self.cost = (1.0 - g) if raw_is_traversable_high else g
        self.cost[~np.isfinite(g)] = 1.0
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.res = float(resolution)
        self.flip_y = bool(flip_y)
        self.h, self.w = self.cost.shape

    def cost_at(self, x: float, y: float) -> float:
        """Nearest-cell terrain cost at world (x, y). Out-of-bounds = lethal.

        See the class docstring for the ``flip_y`` row-order caveat.
        """
        if not math.isfinite(x) or not math.isfinite(y):
            return 1.0
        col = math.floor((x - self.origin_x) / self.res)
        iy = math.floor((y - self.origin_y) / self.res)
        row = (self.h - 1 - iy) if self.flip_y else iy
        if col < 0 or row < 0 or col >= self.w or row >= self.h:
            return 1.0
        return float(self.cost[row, col])


def _load_raster(path: str) -> np.ndarray | None:
    # Try GDAL first (handles GeoTIFF + geotransform elsewhere).
    try:
        from osgeo import gdal  # type: ignore
        ds = gdal.Open(path)
        if ds is not None:
            return np.array(ds.GetRasterBand(1).ReadAsArray(), dtype=np.float32)
    except Exception:
        pass
    # Then Pillow (PNG/PGM/TIFF).
    try:
        from PIL import Image  # type: ignore
        return np.array(Image.open(path), dtype=np.float32)
    except Exception:
        pass
    # Then a raw .npy.
    try:
        return np.load(path).astype(np.float32)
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
    if grid.ndim == 3:  # RGB(A) -> single band
        grid = grid[:, :, 0]
    return TerrainCostmap(grid, origin_x, origin_y, resolution,
                          raw_is_traversable_high, flip_y)
