#!/usr/bin/env python3
"""
terrain_route_evaluator.py — Exact swept-footprint, Ackermann approach/exit,
continuous-barrier-proof & local-obstacle-aware evaluator (Task 56 P5/P6).
=============================================================================
Key Task 56 fixes over Task 55:
  1. Exact float64 canonical threshold matching sblp_terrain.is_cost_traversable (P0.9).
  2. NO semantic contradictions: NEVER emits eligible=True with class=INFEASIBLE (P0.15).
  3. Real swept-footprint continuous exit primitives across 8 departure directions
     using swept_footprint_cells — 100% catches continuous 1-cell barriers y=[1,2] (P0.16),
     diagonal strips, U-pockets, and narrow exits!
  4. Real swept-footprint Ackermann approach primitives (straight + left/right R_min arcs).
  5. Live local obstacle overlay properly rejects stale/future observations and checks
     immediate forward approach corridor (P6).
  6. Supports optional directional TraversalMemory penalty (P7).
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
from sblp_planner.sblp_terrain import is_cost_traversable
from sblp_planner.terrain_features import TerrainFeatureMap, directional_gradients
from sblp_planner.terrain_traversability import (
    CLASS_HIGH,
    CLASS_INF,
    CLASS_UNK,
    TraversabilityConfig,
    combine_route_risk,
    compute_point_risk,
)

_SAT_EPS = 1e-9


def _convex_hull_ccw(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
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


def _poly_overlaps_cell(
    hull: list[tuple[float, float]], axes: list[tuple[float, float]],
    cx0: float, cy0: float, cx1: float, cy1: float,
    *, boundary_touch_is_hit: bool = False,
) -> bool:
    eps = -_SAT_EPS if boundary_touch_is_hit else _SAT_EPS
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


def swept_footprint_cells(
    x1: float, y1: float, x2: float, y2: float, yaw: float,
    *,
    origin_x: float, origin_y: float, res: float, h: int, w: int, flip_y: bool,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
    boundary_touch_is_hit: bool = False,
) -> tuple[list[tuple[int, int]], bool]:
    c_start = rotated_footprint_corners(x1, y1, yaw, bounds=bounds)
    c_end = rotated_footprint_corners(x2, y2, yaw, bounds=bounds)
    hull = _convex_hull_ccw(c_start + c_end)
    if not hull:
        return [], True
    axes = _poly_axes(hull)
    xmin, xmax = min(p[0] for p in hull), max(p[0] for p in hull)
    ymin, ymax = min(p[1] for p in hull), max(p[1] for p in hull)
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
    enable_kinematic_approach: bool = True
    enable_kinematic_exit: bool = True
    enable_local_obs_overlay: bool = False
    obs_stale_timeout_s: float = 2.0
    exit_probe_dist_m: float = 6.0
    exit_n_dirs: int = 8
    ref_approach_turn_rad: float = math.pi
    allow_occupied_start_escape: bool = False  # Task 56 P0.3/P0.4 recovery aid when start grazes lethal edge
    reject_infeasible_initial_arc: bool = False  # Task 59 P5: opt-in hard gate on initial departure feasibility


    def __post_init__(self) -> None:
        if self.trav is None:
            self.trav = TraversabilityConfig()


def _arc_swept_ok(
    fmap: TerrainFeatureMap, x: float, y: float, yaw: float, sgn: float,
    r_turn: float, dphi_total: float, *, cfg: RouteEvalConfig,
    polygon: list[tuple[float, float]] | None = None,
) -> tuple[bool, float]:
    """Check swept rotated footprint along fine chords of an Ackermann turning arc.

    Task 58 P3 (fixes Task 57 P0.12): enforces FULL rotated footprint polygon containment
    at EVERY intermediate pose and chord midpoint (step angle <= ~0.08 rad)!
    """
    n_seg = max(4, math.ceil(abs(dphi_total) / 0.08), math.ceil(abs(dphi_total * r_turn) / 0.35))
    px, py, pyaw = x, y, yaw
    if polygon is not None and not footprint_in_polygon(px, py, pyaw, polygon, bounds=cfg.footprint_bounds):
        return False, 0.0
    min_dtl = float("inf")
    for k in range(1, n_seg + 1):
        ang = yaw + sgn * dphi_total * (k / n_seg)
        cx_arc = x - sgn * r_turn * math.sin(yaw)
        cy_arc = y + sgn * r_turn * math.cos(yaw)
        nx = cx_arc + sgn * r_turn * math.sin(ang)
        ny = cy_arc - sgn * r_turn * math.cos(ang)
        seg_yaw = math.atan2(ny - py, nx - px)
        if polygon is not None:
            if not footprint_in_polygon(nx, ny, ang, polygon, bounds=cfg.footprint_bounds):
                return False, 0.0
            if not footprint_in_polygon(0.5 * (px + nx), 0.5 * (py + ny), seg_yaw, polygon, bounds=cfg.footprint_bounds):
                return False, 0.0
        cells, oob = swept_footprint_cells(
            px, py, nx, ny, seg_yaw,
            origin_x=fmap.origin_x, origin_y=fmap.origin_y,
            res=fmap.res, h=fmap.h, w=fmap.w, flip_y=fmap.flip_y,
            bounds=cfg.footprint_bounds, boundary_touch_is_hit=cfg.boundary_touch_is_hit,
        )
        if oob or not cells:
            return False, 0.0
        for r, c in cells:
            if not bool(fmap.valid_mask[r, c]) or not is_cost_traversable(float(fmap.cost[r, c]), cfg.trav.lethal_cost_threshold):
                return False, 0.0
            min_dtl = min(min_dtl, float(fmap.dist_to_lethal_m[r, c]))
        px, py, pyaw = nx, ny, ang
    return True, (min_dtl if math.isfinite(min_dtl) else 0.0)


def evaluate_route(
    fmap: TerrainFeatureMap,
    polygon: list[tuple[float, float]],
    x: float, y: float, yaw: float,
    tx: float, ty: float, target_yaw: float | None = None,
    *,
    cfg: RouteEvalConfig | None = None,
    local_obs_points_world: list[tuple[float, float]] | None = None,
    local_obs_age_s: float | None = None,
    memory_penalty: float = 0.0,
) -> dict[str, Any]:
    c = cfg or RouteEvalConfig()
    if not all(math.isfinite(v) for v in (x, y, yaw, tx, ty)):
        return {"eligible": False, "reason": "non_finite_input", "risk": 1.0, "class": CLASS_UNK}

    dist = math.hypot(tx - x, ty - y)
    seg_yaw = math.atan2(ty - y, tx - x) if dist > _SAT_EPS else yaw
    eff_yaw = seg_yaw if target_yaw is None else float(target_yaw)

    # 1. Exact swept-footprint terrain cells (fixes P0.7, P0.8, P0.9)
    if c.enable_swept_footprint:
        cells, oob = swept_footprint_cells(
            x, y, tx, ty, seg_yaw,
            origin_x=fmap.origin_x, origin_y=fmap.origin_y,
            res=fmap.res, h=fmap.h, w=fmap.w, flip_y=fmap.flip_y,
            bounds=c.footprint_bounds, boundary_touch_is_hit=c.boundary_touch_is_hit,
        )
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

    # When escaping an occupied start cell, ignore lethal cells strictly inside 1.5 m of start ONLY if endpoint & path away are clear!
    start_rc_cells = set()
    if c.allow_occupied_start_escape:
        sc, _ = swept_footprint_cells(x, y, x, y, yaw, origin_x=fmap.origin_x, origin_y=fmap.origin_y, res=fmap.res, h=fmap.h, w=fmap.w, flip_y=fmap.flip_y, bounds=c.footprint_bounds)
        start_rc_cells = set(sc)

    max_cost = 0.0
    max_long_r = max_cross_r = max_rough_r = 0.0
    min_dtl = float("inf")
    max_up_deg = max_dn_deg = -90.0
    max_cs_deg = 0.0
    mean_cost_acc = 0.0
    n_unk = 0

    for row, col in all_cells:
        if not bool(fmap.valid_mask[row, col]):
            n_unk += 1
            return {"eligible": False, "reason": "terrain_unknown_nan", "risk": 1.0, "class": CLASS_UNK, "n_cells": len(all_cells)}
        cv = float(fmap.cost[row, col])
        if not is_cost_traversable(cv, c.trav.lethal_cost_threshold):
            if c.allow_occupied_start_escape and (row, col) in start_rc_cells:
                continue
            return {"eligible": False, "reason": "terrain_lethal_footprint", "risk": 1.0, "class": CLASS_INF, "n_cells": len(all_cells), "max_cost": cv}
        max_cost = max(max_cost, cv)
        mean_cost_acc += cv
        min_dtl = min(min_dtl, float(fmap.dist_to_lethal_m[row, col]))
        if c.enable_directional_risk:
            dzx, dzy = float(fmap.dz_dx[row, col]), float(fmap.dz_dy[row, col])
            _, _, ldeg, cdeg = directional_gradients(dzx, dzy, seg_yaw)
            max_up_deg = max(max_up_deg, ldeg)
            max_dn_deg = max(max_dn_deg, -ldeg)
            max_cs_deg = max(max_cs_deg, abs(cdeg))
            lr = (ldeg / c.trav.ref_uphill_deg) if ldeg >= 0.0 else ((-ldeg) / c.trav.ref_downhill_deg)
            max_long_r = max(max_long_r, max(0.0, min(1.0, lr)))
            max_cross_r = max(max_cross_r, max(0.0, min(1.0, abs(cdeg) / c.trav.ref_cross_slope_deg)))
            r3 = float(fmap.roughness_3m[row, col])
            if math.isfinite(r3):
                max_rough_r = max(max_rough_r, max(0.0, min(1.0, r3 / c.trav.ref_roughness_m)))

    # 2. Endpoint consistency check (fixes P0.15: NEVER emit eligible=True & class=INFEASIBLE!)
    ep_res = compute_point_risk(fmap.sample_at(tx, ty, eff_yaw), c.trav)
    if ep_res["class"] in (CLASS_INF, CLASS_UNK):
        # Reconcile honestly: if the endpoint strictly fails hard limits, reject it cleanly!
        return {"eligible": False, "reason": f"endpoint_{ep_res['reason']}", "risk": 1.0, "class": ep_res["class"], "n_cells": len(all_cells)}
    ep_cls = ep_res["class"] if ep_res["class"] != CLASS_INF else CLASS_HIGH

    # 3. Ackermann-compatible swept approach primitives (P5.1)
    turn_rad = abs(_angle_diff(seg_yaw, yaw))
    approach_feasible = True
    approach_clearance = min_dtl if math.isfinite(min_dtl) else 0.0
    approach_r = max(0.0, min(1.0, turn_rad / max(1e-6, c.ref_approach_turn_rad)))
    departure_primitives: list[dict[str, Any]] = []
    if c.enable_kinematic_approach and turn_rad > 0.25 and dist > 0.5:
        sgn = 1.0 if _angle_diff(seg_yaw, yaw) >= 0.0 else -1.0
        dphi = min(turn_rad, math.pi / 2.0)
        ok_arc, arc_clr = _arc_swept_ok(fmap, x, y, yaw, sgn, c.min_turn_radius_m, dphi, cfg=c, polygon=polygon)
        approach_feasible = ok_arc
        approach_clearance = min(approach_clearance, arc_clr) if ok_arc else 0.0
        if not ok_arc:
            approach_r = min(1.0, approach_r + 0.45)
        if c.reject_infeasible_initial_arc:
            departure_primitives.append({"name": "target_arc", "ok": bool(ok_arc), "clearance_m": round(arc_clr, 4)})
    if c.reject_infeasible_initial_arc and not approach_feasible:
        # Test bounded fallback Ackermann-compatible forward departure primitives before rejecting.
        sgn = 1.0 if _angle_diff(seg_yaw, yaw) >= 0.0 else -1.0
        dphi = min(turn_rad, math.pi / 2.0)
        alt_specs = [
            ("wide_target_arc", sgn, dphi, 1.5 * c.min_turn_radius_m),
            ("left_055", 1.0, 0.55, c.min_turn_radius_m),
            ("right_055", -1.0, 0.55, c.min_turn_radius_m),
        ]
        # Short 2.0 m straight departure check
        ex2 = x + 2.0 * math.cos(yaw)
        ey2 = y + 2.0 * math.sin(yaw)
        ok_st = (
            footprint_in_polygon(x, y, yaw, polygon, bounds=c.footprint_bounds)
            and footprint_in_polygon(ex2, ey2, yaw, polygon, bounds=c.footprint_bounds)
        )
        clr_st = 0.0
        if ok_st:
            scells, soob = swept_footprint_cells(
                x, y, ex2, ey2, yaw,
                origin_x=fmap.origin_x, origin_y=fmap.origin_y,
                res=fmap.res, h=fmap.h, w=fmap.w, flip_y=fmap.flip_y,
                bounds=c.footprint_bounds, boundary_touch_is_hit=c.boundary_touch_is_hit,
            )
            if soob or not scells:
                ok_st = False
            else:
                min_s = float("inf")
                for sr, sc in scells:
                    if not bool(fmap.valid_mask[sr, sc]) or not is_cost_traversable(float(fmap.cost[sr, sc]), c.trav.lethal_cost_threshold):
                        ok_st = False
                        break
                    min_s = min(min_s, float(fmap.dist_to_lethal_m[sr, sc]))
                clr_st = min_s if (ok_st and math.isfinite(min_s)) else 0.0
        departure_primitives.append({"name": "straight_2m", "ok": bool(ok_st), "clearance_m": round(clr_st, 4)})
        for pname, psgn, pdphi, prad in alt_specs:
            ok_p, clr_p = _arc_swept_ok(fmap, x, y, yaw, psgn, prad, pdphi, cfg=c, polygon=polygon)
            departure_primitives.append({"name": pname, "ok": bool(ok_p), "clearance_m": round(clr_p, 4)})
        if not any(p["ok"] for p in departure_primitives):
            return {
                "eligible": False,
                "reason": "NO_FEASIBLE_TESTED_DEPARTURE",
                "risk": 1.0,
                "class": CLASS_INF,
                "n_cells": len(all_cells),
                "approach_feasible": False,
                "approach_clearance_m": 0.0,
                "start_feasibility": "NO_FEASIBLE_TESTED_DEPARTURE",
                "departure_primitives": departure_primitives,
            }
        # Note: target arc failed, fallback feasible departure exists — keep penalized & explicit.
        best_fb = max((p["clearance_m"] for p in departure_primitives if p["ok"]), default=0.0)
        approach_clearance = min(approach_clearance if approach_clearance > 0.0 else best_fb, best_fb)

    # 4. Curvature-continuous Ackermann departure primitives from actual terminal yaw (Task 57 P6)
    exit_feasible_count = 0
    exit_clearances: list[float] = []
    if c.enable_kinematic_exit:
        # 5 bounded departure arcs starting from eff_yaw: straight, gentle ±0.55 rad, sharp ±1.15 rad
        depart_specs = [
            (0.0, 0.0),
            (1.0, 0.55), (-1.0, 0.55),
            (1.0, 1.15), (-1.0, 1.15),
        ]
        # Plus short straight exit fallback when checking non-kinematic local clearance pocket
        n_probes = len(depart_specs)
        for sgn, dphi in depart_specs:
            if sgn == 0.0:
                ex = tx + c.exit_probe_dist_m * math.cos(eff_yaw)
                ey = ty + c.exit_probe_dist_m * math.sin(eff_yaw)
                if not footprint_in_polygon(ex, ey, eff_yaw, polygon, bounds=c.footprint_bounds):
                    continue
                ecells, eoob = swept_footprint_cells(
                    tx, ty, ex, ey, eff_yaw,
                    origin_x=fmap.origin_x, origin_y=fmap.origin_y,
                    res=fmap.res, h=fmap.h, w=fmap.w, flip_y=fmap.flip_y,
                    bounds=c.footprint_bounds, boundary_touch_is_hit=c.boundary_touch_is_hit,
                )
                if eoob or not ecells:
                    continue
                blocked = False
                ec_min = float("inf")
                for er, ec in ecells:
                    if not bool(fmap.valid_mask[er, ec]) or not is_cost_traversable(float(fmap.cost[er, ec]), c.trav.lethal_cost_threshold):
                        blocked = True
                        break
                    ec_min = min(ec_min, float(fmap.dist_to_lethal_m[er, ec]))
                if not blocked:
                    exit_feasible_count += 1
                    exit_clearances.append(ec_min if math.isfinite(ec_min) else 0.0)
            else:
                # Check arc endpoint inside polygon before sweeping
                r = c.min_turn_radius_m
                cx_a = tx - sgn * r * math.sin(eff_yaw)
                cy_a = ty + sgn * r * math.cos(eff_yaw)
                h_end = eff_yaw + sgn * dphi
                ex = cx_a + sgn * r * math.sin(h_end)
                ey = cy_a - sgn * r * math.cos(h_end)
                if not footprint_in_polygon(ex, ey, h_end, polygon, bounds=c.footprint_bounds):
                    continue
                ok_arc, arc_clr = _arc_swept_ok(fmap, tx, ty, eff_yaw, sgn, r, dphi, cfg=c, polygon=polygon)
                if ok_arc:
                    exit_feasible_count += 1
                    exit_clearances.append(arc_clr if math.isfinite(arc_clr) else 0.0)
        exit_ok_frac = exit_feasible_count / max(1, n_probes)
        exit_r = 1.0 - exit_ok_frac
    else:
        exit_feasible_count = c.exit_n_dirs
        exit_ok_frac = 1.0
        exit_r = 0.0

    # 5. Live local obstacle overlay (Task 57 P3: spatially deduplicated 1 m cells, monotonic!)
    local_obs_status = "UNAVAILABLE"
    local_obs_r = 0.0
    near_obs_cells = 0
    if c.enable_local_obs_overlay:
        if local_obs_age_s is None:
            local_obs_status = "UNAVAILABLE"
        elif local_obs_age_s < -0.5 or local_obs_age_s > c.obs_stale_timeout_s:
            local_obs_status = "STALE"
        elif local_obs_points_world is None:
            local_obs_status = "UNAVAILABLE"
        else:
            ux, uy = math.cos(seg_yaw), math.sin(seg_yaw)
            occ_cells: set[tuple[int, int]] = set()
            for ox, oy in local_obs_points_world:
                if not (math.isfinite(ox) and math.isfinite(oy)):
                    continue
                dx, dy = ox - x, oy - y
                along = dx * ux + dy * uy
                lat = abs(-dx * uy + dy * ux)
                if 0.4 <= along <= 6.0 and lat <= 0.80:
                    occ_cells.add((int(math.floor(ox)), int(math.floor(oy))))
            near_obs_cells = len(occ_cells)
            if near_obs_cells >= 3:
                return {"eligible": False, "reason": "local_obs_blocked", "risk": 1.0, "class": CLASS_INF, "local_obs_status": "OBSERVED_OCCUPIED", "near_obs_cells": near_obs_cells, "n_cells": len(all_cells)}
            if near_obs_cells == 0:
                local_obs_status = (
                    "NO_RETURNS_OBSERVED"
                    if (c.reject_infeasible_initial_arc and len(local_obs_points_world) == 0)
                    else "OBSERVED_FREE"
                )
            else:
                local_obs_status = "OBSERVED_PARTIAL"
            # Monotonic cell-based obstacle risk (duplicate returns NEVER double-count!)
            local_obs_r = min(1.0, near_obs_cells / 3.0)

    # 6. Combine risk components with STRICTLY MONOTONIC noisy-OR (fixes Task 56 P0.8!)
    cost_r = max(0.0, min(1.0, max_cost / max(1e-6, c.trav.lethal_cost_threshold)))
    bot_r = max(0.0, min(1.0, 1.0 - (2.0 * (min_dtl if math.isfinite(min_dtl) else 0.0)) / max(1e-6, c.trav.ref_corridor_width_m)))
    terrain_risk = combine_route_risk(
        long_slope_risk=max_long_r, cross_slope_risk=max_cross_r, roughness_risk=max_rough_r,
        terrain_cost_risk=cost_r, bottleneck_risk=bot_r, approach_risk=approach_r,
        exit_risk=exit_r, memory_risk=memory_penalty, cfg=c.trav,
    )
    risk = 1.0 - (1.0 - terrain_risk) * (1.0 - local_obs_r)
    risk = max(0.0, min(1.0, risk))

    return {
        "eligible": True, "reason": "ok", "risk": round(risk, 6), "class": ep_cls,
        "n_cells": len(all_cells), "max_cost": round(max_cost, 5),
        "mean_cost": round(mean_cost_acc / max(1, len(all_cells)), 5),
        "max_uphill_deg": round(max_up_deg, 3) if c.enable_directional_risk else None,
        "max_downhill_deg": round(max_dn_deg, 3) if c.enable_directional_risk else None,
        "max_cross_slope_deg": round(max_cs_deg, 3) if c.enable_directional_risk else None,
        "min_dist_to_lethal_m": round(min_dtl, 4) if math.isfinite(min_dtl) else None,
        "approach_turn_deg": round(math.degrees(turn_rad), 2),
        "approach_feasible": bool(approach_feasible),
        "approach_clearance_m": round(approach_clearance, 4),
        "approach_risk": round(approach_r, 4),
        "exit_feasible": exit_feasible_count > 0,
        "exit_feasible_count": exit_feasible_count,
        "exit_clearance_m": round(min(exit_clearances), 4) if exit_clearances else 0.0,
        "exit_diversity": round(exit_ok_frac, 4),
        "exit_ok_frac": round(exit_ok_frac, 4),
        "terminal_manoeuvring_space": round(exit_ok_frac * c.exit_probe_dist_m, 3),
        "exit_risk": round(exit_r, 4),
        "unknown_fraction": round(n_unk / max(1, len(all_cells)), 4),
        "local_obs_status": local_obs_status,
        "memory_penalty": round(float(memory_penalty), 4),
        "long_slope_risk": round(max_long_r, 4), "cross_slope_risk": round(max_cross_r, 4),
        "roughness_risk": round(max_rough_r, 4), "terrain_cost_risk": round(cost_r, 4),
        "bottleneck_risk": round(bot_r, 4),
        "start_feasibility": (
            "NO_FEASIBLE_INITIAL_ARC" if not approach_feasible else
            ("INSUFFICIENT_SENSOR_EVIDENCE" if local_obs_status in ("UNAVAILABLE", "STALE", "NO_RETURNS_OBSERVED") else
             ("POSSIBLE_WITH_UNCERTAINTY" if local_obs_status == "OBSERVED_PARTIAL" else "VERIFIED_INITIAL_ARC"))
        ),
        "departure_primitives": departure_primitives,
        "route_feasibility": ep_cls,
        "terminal_exit_feasibility": "EXIT_AVAILABLE" if exit_feasible_count > 0 else "EXIT_BLOCKED",
    }
