#!/usr/bin/env python3
"""
terrain_route_evaluator.py — Exact swept-footprint, approach, exit & connectivity
evaluator for Terrain-Aware SBLP (TA-SBLP).
==================================================================================
Fixes Task 54 / Task 55 P0.7 and P0.8 mathematically:
  - Uses exact 2D Separating Axis Theorem (SAT) overlap testing between the
    swept rotated vehicle footprint polygon (convex hull of start and end
    rotated URDF rectangles — a hexagon / rectangle) and every candidate
    raster cell inside its tight AABB.
  - Immune to discrete point-sampling misses on diagonals (P0.8) and immune
    to centerline-only blind spots where lateral footprint overlaps lethal
    terrain (P0.7).
  - Explicit boundary-touch semantics (``boundary_touch_is_hit=False`` means
    strict interior overlap only; exact grazing along cell border x=1.0 is
    NOT penalized, while y_max=1.205 overlapping [1,2] IS strictly caught!).
  - Evaluates Ackermann-compatible initial approach arc (turning radius
    ``min_turn_radius_m=3.36 m``), bounded endpoint exit fan, and raster
    connected-component reachability (clearly labeled as raster connectivity,
    NOT full kinodynamic planning).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from sblp_planner.sblp_core import (
    ALPHA_FULL_COLLISION_BOUNDS,
    footprint_in_polygon,
    rotated_footprint_corners,
)
from sblp_planner.terrain_features import TerrainFeatureMap, directional_gradients
from sblp_planner.terrain_traversability import (
    CLASS_INF,
    CLASS_UNK,
    TraversabilityConfig,
    combine_route_risk,
    compute_point_risk,
)

_SAT_EPS = 1e-9


def _convex_hull_ccw(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Andrew's monotone chain convex hull in CCW order."""
    s = sorted(set((float(x), float(y)) for x, y in pts))
    if len(s) <= 2:
        return s

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in s:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= _SAT_EPS:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(s):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= _SAT_EPS:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _poly_overlaps_cell(
    hull: list[tuple[float, float]],
    axes: list[tuple[float, float]],
    cx0: float, cy0: float, cx1: float, cy1: float,
    *,
    boundary_touch_is_hit: bool = False,
) -> bool:
    """Exact SAT overlap test between convex polygon ``hull`` and axis-aligned cell."""
    eps = -_SAT_EPS if boundary_touch_is_hit else _SAT_EPS
    # Fast AABB separation check
    hxs = [p[0] for p in hull]
    hys = [p[1] for p in hull]
    if max(hxs) <= cx0 + eps or min(hxs) >= cx1 - eps:
        return False
    if max(hys) <= cy0 + eps or min(hys) >= cy1 - eps:
        return False
    cell_pts = ((cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1))
    for ax, ay in axes:
        hp = [p[0] * ax + p[1] * ay for p in hull]
        cp = [p[0] * ax + p[1] * ay for p in cell_pts]
        if max(hp) <= min(cp) + eps or max(cp) <= min(hp) + eps:
            return False
    return True


def _poly_axes(hull: list[tuple[float, float]]) -> list[tuple[float, float]]:
    axes = []
    n = len(hull)
    for i in range(n):
        p1, p2 = hull[i], hull[(i + 1) % n]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        ln = math.hypot(dx, dy)
        if ln > _SAT_EPS:
            axes.append((-dy / ln, dx / ln))
    return axes


def swept_footprint_cells(
    x1: float, y1: float, x2: float, y2: float, yaw: float,
    *,
    origin_x: float, origin_y: float, res: float, h: int, w: int, flip_y: bool,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
    boundary_touch_is_hit: bool = False,
) -> tuple[list[tuple[int, int]], bool]:
    """Return all raster ``(row, col)`` cells intersected by the swept rotated footprint.

    Returns ``(cells, went_out_of_bounds)``.
    """
    c_start = rotated_footprint_corners(x1, y1, yaw, bounds=bounds)
    c_end = rotated_footprint_corners(x2, y2, yaw, bounds=bounds)
    hull = _convex_hull_ccw(c_start + c_end)
    if not hull:
        return [], True
    axes = _poly_axes(hull)

    xmin = min(p[0] for p in hull)
    xmax = max(p[0] for p in hull)
    ymin = min(p[1] for p in hull)
    ymax = max(p[1] for p in hull)

    col_lo = math.floor((xmin - origin_x) / res)
    col_hi = math.floor((xmax - origin_x) / res)
    iy_lo = math.floor((ymin - origin_y) / res)
    iy_hi = math.floor((ymax - origin_y) / res)

    oob = False
    cells: list[tuple[int, int]] = []
    for col in range(col_lo, col_hi + 1):
        cx0 = origin_x + col * res
        cx1 = cx0 + res
        for iy in range(iy_lo, iy_hi + 1):
            cy0 = origin_y + iy * res
            cy1 = cy0 + res
            if not _poly_overlaps_cell(hull, axes, cx0, cy0, cx1, cy1, boundary_touch_is_hit=boundary_touch_is_hit):
                continue
            row = (h - 1 - iy) if flip_y else iy
            if col < 0 or row < 0 or col >= w or row >= h:
                oob = True
            else:
                cells.append((row, col))
    return cells, oob


def _angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


@dataclass
class RouteEvalConfig:
    trav: TraversabilityConfig = None  # type: ignore[assignment]
    min_turn_radius_m: float = 3.36
    footprint_bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS
    boundary_touch_is_hit: bool = False
    enable_swept_footprint: bool = True
    enable_directional_risk: bool = True
    enable_approach_exit: bool = True
    enable_connectivity_check: bool = False  # optional hard reject vs risk
    # Local obstacle overlay (P3.5, opt-in)
    enable_local_obs_overlay: bool = False
    obs_stale_timeout_s: float = 2.0
    # Exit fan parameters
    exit_probe_dist_m: float = 6.0
    exit_n_dirs: int = 8
    # Approach turn penalty: large immediate turn (like W5/beta's 160 deg!) gets higher risk
    ref_approach_turn_rad: float = math.pi

    def __post_init__(self) -> None:
        if self.trav is None:
            self.trav = TraversabilityConfig()


def evaluate_route(
    fmap: TerrainFeatureMap,
    polygon: list[tuple[float, float]],
    x: float, y: float, yaw: float,
    tx: float, ty: float, target_yaw: float | None = None,
    *,
    cfg: RouteEvalConfig | None = None,
    local_obs_points_world: list[tuple[float, float]] | None = None,
    local_obs_age_s: float | None = None,
) -> dict[str, Any]:
    """Full terrain-aware evaluation of candidate segment ``(x,y,yaw) -> (tx,ty,target_yaw)``.

    Never inspects simulator ground truth. Zero silent pass on NaN/OOB terrain.
    """
    c = cfg or RouteEvalConfig()
    if not all(math.isfinite(v) for v in (x, y, yaw, tx, ty)):
        return {"eligible": False, "reason": "non_finite_input", "risk": 1.0, "class": CLASS_UNK}

    dist = math.hypot(tx - x, ty - y)
    seg_yaw = math.atan2(ty - y, tx - x) if dist > _SAT_EPS else yaw
    eff_yaw = seg_yaw if target_yaw is None else float(target_yaw)

    # 1. Exact swept-footprint terrain cells (fixes P0.7 and P0.8!)
    if c.enable_swept_footprint:
        cells, oob = swept_footprint_cells(
            x, y, tx, ty, seg_yaw,
            origin_x=fmap.origin_x, origin_y=fmap.origin_y,
            res=fmap.res, h=fmap.h, w=fmap.w, flip_y=fmap.flip_y,
            bounds=c.footprint_bounds, boundary_touch_is_hit=c.boundary_touch_is_hit,
        )
        # Also include terminal rotated footprint if target_yaw != seg_yaw
        term_cells, term_oob = swept_footprint_cells(
            tx, ty, tx, ty, eff_yaw,
            origin_x=fmap.origin_x, origin_y=fmap.origin_y,
            res=fmap.res, h=fmap.h, w=fmap.w, flip_y=fmap.flip_y,
            bounds=c.footprint_bounds, boundary_touch_is_hit=c.boundary_touch_is_hit,
        )
        all_cells = list(set(cells) | set(term_cells))
        if oob or term_oob or not all_cells:
            return {"eligible": False, "reason": "terrain_oob_or_unknown", "risk": 1.0, "class": CLASS_UNK, "n_cells": len(all_cells)}
    else:
        rc = fmap.world_to_rc(tx, ty)
        if rc is None:
            return {"eligible": False, "reason": "terrain_oob_or_unknown", "risk": 1.0, "class": CLASS_UNK, "n_cells": 0}
        all_cells = [rc]

    max_cost = 0.0
    max_long_r = 0.0
    max_cross_r = 0.0
    max_rough_r = 0.0
    min_dtl = float("inf")
    max_up_deg = -90.0
    max_dn_deg = -90.0
    max_cs_deg = 0.0
    mean_cost_acc = 0.0

    for row, col in all_cells:
        if not bool(fmap.valid_mask[row, col]):
            return {"eligible": False, "reason": "terrain_unknown_nan", "risk": 1.0, "class": CLASS_UNK, "n_cells": len(all_cells)}
        cv = float(fmap.cost[row, col])
        if cv > c.trav.lethal_cost_threshold:
            return {"eligible": False, "reason": "terrain_lethal_footprint", "risk": 1.0, "class": CLASS_INF, "n_cells": len(all_cells), "max_cost": cv}
        max_cost = max(max_cost, cv)
        mean_cost_acc += cv
        dtl = float(fmap.dist_to_lethal_m[row, col])
        min_dtl = min(min_dtl, dtl)
        if c.enable_directional_risk:
            dzx = float(fmap.dz_dx[row, col])
            dzy = float(fmap.dz_dy[row, col])
            _, _, ldeg, cdeg = directional_gradients(dzx, dzy, seg_yaw)
            max_up_deg = max(max_up_deg, ldeg)
            max_dn_deg = max(max_dn_deg, -ldeg)
            max_cs_deg = max(max_cs_deg, abs(cdeg))
            lr = (ldeg / c.trav.ref_uphill_deg) if ldeg >= 0.0 else ((-ldeg) / c.trav.ref_downhill_deg)
            max_long_r = max(max_long_r, max(0.0, min(1.0, lr)))
            max_cross_r = max(max_cross_r, max(0.0, min(1.0, abs(cdeg) / c.trav.ref_cross_slope_deg)))
            r3 = float(fmap.roughness_3m[row, col])
            max_rough_r = max(max_rough_r, max(0.0, min(1.0, r3 / c.trav.ref_roughness_m)))

    # 2. Optional connectivity check
    if c.enable_connectivity_check:
        cc_s = fmap.component_at(x, y)
        cc_t = fmap.component_at(tx, ty)
        if cc_s > 0 and cc_t > 0 and cc_s != cc_t:
            return {"eligible": False, "reason": "disconnected_component", "risk": 1.0, "class": CLASS_INF, "n_cells": len(all_cells)}

    # 3. Approach feasibility (P3.2) & Exit feasibility (P3.3)
    approach_r = 0.0
    exit_r = 0.0
    exit_ok_frac = 1.0
    turn_rad = abs(_angle_diff(seg_yaw, yaw))
    if c.enable_approach_exit:
        # Approach turn magnitude risk (penalizes W5/beta-style 160-deg immediate U-turn!)
        approach_r = max(0.0, min(1.0, turn_rad / max(1e-6, c.ref_approach_turn_rad)))
        # Check initial Ackermann turning arc (length min(dist, pi*R_min/2)) for immediate lethal cell
        if turn_rad > 0.25 and dist > 0.5:
            sgn = 1.0 if _angle_diff(seg_yaw, yaw) >= 0.0 else -1.0
            r_turn = c.min_turn_radius_m
            cx_arc = x - sgn * r_turn * math.sin(yaw)
            cy_arc = y + sgn * r_turn * math.cos(yaw)
            dphi_max = min(turn_rad, math.pi / 2.0)
            arc_hits = 0
            for k in (0.33, 0.66, 1.0):
                ang = yaw + sgn * dphi_max * k
                ax = cx_arc + sgn * r_turn * math.sin(ang)
                ay = cy_arc - sgn * r_turn * math.cos(ang)
                rc_a = fmap.world_to_rc(ax, ay)
                if rc_a is None or not bool(fmap.traversable_mask[rc_a[0], rc_a[1]]):
                    arc_hits += 1
            if arc_hits >= 2:
                approach_r = min(1.0, approach_r + 0.45)

        # Endpoint exit fan: bounded departure directions with valid footprint & terrain
        ok_dirs = 0
        for i in range(max(1, c.exit_n_dirs)):
            h_ex = 2.0 * math.pi * i / c.exit_n_dirs
            ex = tx + c.exit_probe_dist_m * math.cos(h_ex)
            ey = ty + c.exit_probe_dist_m * math.sin(h_ex)
            if not footprint_in_polygon(ex, ey, h_ex, polygon, bounds=c.footprint_bounds):
                continue
            rc_e = fmap.world_to_rc(ex, ey)
            if rc_e is not None and bool(fmap.traversable_mask[rc_e[0], rc_e[1]]):
                # Check midpoint too
                rc_m = fmap.world_to_rc(0.5 * (tx + ex), 0.5 * (ty + ey))
                if rc_m is not None and bool(fmap.traversable_mask[rc_m[0], rc_m[1]]):
                    ok_dirs += 1
        exit_ok_frac = ok_dirs / max(1, c.exit_n_dirs)
        exit_r = 1.0 - exit_ok_frac

    # 4. Optional live local obstacle overlay (P3.5 — strictly timestamp-guarded!)
    local_obs_r = 0.0
    if c.enable_local_obs_overlay and local_obs_points_world and local_obs_age_s is not None and local_obs_age_s <= c.obs_stale_timeout_s:
        # Reject if an observed fresh obstacle sits directly along initial 6 m forward heading
        near_hits = 0
        ux, uy = math.cos(seg_yaw), math.sin(seg_yaw)
        for ox, oy in local_obs_points_world:
            dx, dy = ox - x, oy - y
            along = dx * ux + dy * uy
            lat = abs(-dx * uy + dy * ux)
            if 0.4 <= along <= 6.0 and lat <= 0.75:
                near_hits += 1
        if near_hits >= 3:
            return {"eligible": False, "reason": "local_obs_blocked", "risk": 1.0, "class": CLASS_INF, "near_obs_hits": near_hits, "n_cells": len(all_cells)}
        local_obs_r = min(1.0, near_hits / 3.0)

    # 5. Aggregate route risk
    cost_r = max(0.0, min(1.0, max_cost / max(1e-6, c.trav.lethal_cost_threshold)))
    bot_r = max(0.0, min(1.0, 1.0 - (2.0 * (min_dtl if math.isfinite(min_dtl) else 0.0)) / max(1e-6, c.trav.ref_corridor_width_m)))
    risk = combine_route_risk(
        long_slope_risk=max_long_r,
        cross_slope_risk=max_cross_r,
        roughness_risk=max_rough_r,
        terrain_cost_risk=cost_r,
        bottleneck_risk=bot_r,
        approach_risk=approach_r,
        exit_risk=exit_r,
        cfg=c.trav,
    )
    risk = min(1.0, max(risk, 0.5 * risk + 0.5 * local_obs_r if local_obs_r > 0 else risk))

    # Endpoint classification for reporting
    ep_cls = compute_point_risk(fmap.sample_at(tx, ty, eff_yaw), c.trav)["class"]
    return {
        "eligible": True,
        "reason": "ok",
        "risk": round(risk, 6),
        "class": ep_cls,
        "n_cells": len(all_cells),
        "max_cost": round(max_cost, 5),
        "mean_cost": round(mean_cost_acc / max(1, len(all_cells)), 5),
        "max_uphill_deg": round(max_up_deg, 3) if c.enable_directional_risk else None,
        "max_downhill_deg": round(max_dn_deg, 3) if c.enable_directional_risk else None,
        "max_cross_slope_deg": round(max_cs_deg, 3) if c.enable_directional_risk else None,
        "min_dist_to_lethal_m": round(min_dtl, 4) if math.isfinite(min_dtl) else None,
        "approach_turn_deg": round(math.degrees(turn_rad), 2),
        "approach_risk": round(approach_r, 4),
        "exit_ok_frac": round(exit_ok_frac, 4),
        "exit_risk": round(exit_r, 4),
        "long_slope_risk": round(max_long_r, 4),
        "cross_slope_risk": round(max_cross_r, 4),
        "roughness_risk": round(max_rough_r, 4),
        "terrain_cost_risk": round(cost_r, 4),
        "bottleneck_risk": round(bot_r, 4),
    }
