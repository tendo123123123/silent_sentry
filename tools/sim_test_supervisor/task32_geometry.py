#!/usr/bin/env python3
"""Task 32 P5: Exact complete polygon-polygon intersection & surface clearance.

Replaces corner-only obstacle clearance checks that missed edge crossings
without corner containment (e.g., obstacle (0.68,0) 0.10x0.10 vs Alpha footprint
[-0.685,0.685,-0.405,0.405] at (0,0,0), which overlapped yet corner-only reported +0.355 m).
"""

from __future__ import annotations

import math
from typing import Any

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "2_ugv_fleet_brain" / "sblp_planner"))

from sblp_planner.sblp_core import (  # noqa: E402
    ALPHA_FOOTPRINT_BOUNDS,
    _point_to_segment_distance,
    _segments_properly_or_touch_intersect,
    point_in_polygon,
    rotated_footprint_corners,
)


def _valid_poly(poly: list[tuple[float, float]]) -> bool:
    if not poly or len(poly) < 3:
        return False
    for x, y in poly:
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
    # Check non-zero area
    area2 = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return abs(area2) > 1e-12


def _segment_to_segment_distance(
    a1: tuple[float, float], a2: tuple[float, float],
    b1: tuple[float, float], b2: tuple[float, float],
) -> float:
    if _segments_properly_or_touch_intersect(a1, a2, b1, b2):
        return 0.0
    return min(
        _point_to_segment_distance(a1[0], a1[1], b1[0], b1[1], b2[0], b2[1]),
        _point_to_segment_distance(a2[0], a2[1], b1[0], b1[1], b2[0], b2[1]),
        _point_to_segment_distance(b1[0], b1[1], a1[0], a1[1], a2[0], a2[1]),
        _point_to_segment_distance(b2[0], b2[1], a1[0], a1[1], a2[0], a2[1]),
    )


def exact_polygon_clearance(
    poly_a: list[tuple[float, float]],
    poly_b: list[tuple[float, float]],
) -> dict[str, Any]:
    """Exact minimum Euclidean distance and intersection status between two simple polygons.

    Handles:
      - Separated polygons (positive surface clearance)
      - Edge contact & corner contact (clearance = 0.0, intersects = True)
      - Edge crossing with NO corner inside the other polygon (clearance = 0.0, intersects = True)
      - Complete containment in either direction (clearance = 0.0, intersects = True)
      - Arbitrary rotations
      - Degenerate/non-finite inputs (valid = False, distance = None)
    """
    if not _valid_poly(poly_a) or not _valid_poly(poly_b):
        return {"valid": False, "intersects": None, "min_distance_m": None, "reason": "degenerate_or_non_finite"}

    na, nb = len(poly_a), len(poly_b)
    # 1. Any vertex strictly inside or on boundary of the other polygon?
    for p in poly_a:
        if point_in_polygon(p[0], p[1], poly_b, include_boundary=True):
            return {"valid": True, "intersects": True, "min_distance_m": 0.0, "reason": "a_vertex_in_b"}
    for p in poly_b:
        if point_in_polygon(p[0], p[1], poly_a, include_boundary=True):
            return {"valid": True, "intersects": True, "min_distance_m": 0.0, "reason": "b_vertex_in_a"}

    # 2. Any edge pair intersects (catches edge-crossing without corner containment!)?
    min_d = float("inf")
    for i in range(na):
        a1, a2 = poly_a[i], poly_a[(i + 1) % na]
        for j in range(nb):
            b1, b2 = poly_b[j], poly_b[(j + 1) % nb]
            d = _segment_to_segment_distance(a1, a2, b1, b2)
            if d == 0.0:
                return {"valid": True, "intersects": True, "min_distance_m": 0.0, "reason": "edge_intersection"}
            if d < min_d:
                min_d = d

    return {
        "valid": True,
        "intersects": False,
        "min_distance_m": round(min_d, 6) if math.isfinite(min_d) else None,
        "reason": "separated",
    }


def rectangle_poly(cx: float, cy: float, sx: float, sy: float, yaw: float = 0.0) -> list[tuple[float, float]]:
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(sx) and math.isfinite(sy) and math.isfinite(yaw)):
        return []
    if sx <= 0.0 or sy <= 0.0:
        return []
    hx, hy = sx * 0.5, sy * 0.5
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (cx + lx * c - ly * s, cy + lx * s + ly * c)
        for lx, ly in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
    ]


def exact_vehicle_obstacle_clearance(
    vx: float, vy: float, vyaw: float,
    ox: float, oy: float, sx: float, sy: float, oyaw: float = 0.0,
    bounds: tuple[float, float, float, float] = ALPHA_FOOTPRINT_BOUNDS,
) -> dict[str, Any]:
    if not all(math.isfinite(u) for u in (vx, vy, vyaw, ox, oy, sx, sy, oyaw)):
        return {"valid": False, "intersects": None, "min_distance_m": None, "reason": "non_finite_input"}
    vpoly = rotated_footprint_corners(vx, vy, vyaw, bounds)
    opoly = rectangle_poly(ox, oy, sx, sy, oyaw)
    return exact_polygon_clearance(vpoly, opoly)


def corner_only_vehicle_obstacle_clearance(
    vx: float, vy: float, vyaw: float,
    ox: float, oy: float, sx: float, sy: float,
    bounds: tuple[float, float, float, float] = ALPHA_FOOTPRINT_BOUNDS,
) -> float | None:
    """Reproduces historical Task 31 corner-only defect strictly for regression comparison."""
    from sblp_planner.sblp_core import signed_distance_to_polygon
    hx, hy = sx * 0.5, sy * 0.5
    obs_rect = [(ox - hx, oy - hy), (ox + hx, oy - hy), (ox + hx, oy + hy), (ox - hx, oy + hy)]
    corners = rotated_footprint_corners(vx, vy, vyaw, bounds)
    min_d = float("inf")
    for cx, cy in corners:
        if point_in_polygon(cx, cy, obs_rect, include_boundary=True):
            return 0.0
        min_d = min(min_d, -signed_distance_to_polygon(cx, cy, obs_rect))
    return round(min_d, 6) if math.isfinite(min_d) else None
