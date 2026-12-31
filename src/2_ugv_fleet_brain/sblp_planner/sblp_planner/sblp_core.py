#!/usr/bin/env python3
"""
sblp_core.py — ROS-free core for the Spatially-Bounded Lévy Patrol (SBLP).
==========================================================================
All SBLP mathematics (heavy-tailed step sampling, geo-fenced rejection
sampling, boundary recovery, pure-pursuit steering, and micro-burst parameter
application) live here, decoupled from ROS so they can be unit-tested
deterministically. The ROS node (sblp_node.py) is a thin I/O wrapper around
this class.

Design notes
------------
* Randomness is injected via a ``random.Random`` instance so tests seed it for
  reproducible waypoints.
* Geo-fence polygons are plain ``[(x, y), ...]`` lists in the map/odom frame.
* All public methods are pure w.r.t. inputs except for the RNG and the mutable
  ``beta`` / ``l_max`` / ``polygon`` fields, which the Base Station may stretch
  at runtime via :meth:`apply_micro_burst`.
"""
from __future__ import annotations

import json
import math
import random
from sblp_planner.sblp_terrain import is_cost_traversable
from dataclasses import dataclass, field


# ── Geometry helpers ────────────────────────────────────────────────────────
# Exact URDF footprint bounds for Alpha in base_footprint frame (from bot.urdf.xacro):
#   chassis box 1.37 x 0.37 m centered at (0,0) -> x in [-0.685, +0.685]
#   storage box 0.80 x 1.37 m rotated 90 deg    -> x in [-0.685, +0.685], y in [-0.400, +0.400]
#   front wheels x=+0.39, y=±0.34, width=0.13   -> y in [-0.405, +0.405]
#   rear wheels  x=-0.51, y=±0.335, r=0.175     -> x_min=-0.685, y in [-0.400, +0.400]
#   rgb_camera collision 0.03x0.05 at x=+0.685  -> x_max=+0.700 (full collision bounds)
ALPHA_FOOTPRINT_BOUNDS = (-0.685, 0.685, -0.405, 0.405)  # (x_min, x_max, y_min, y_max)
ALPHA_FULL_COLLISION_BOUNDS = (-0.685, 0.700, -0.405, 0.405)
_GEOM_EPS = 1e-9
_ALLOWED_MICRO_BURST_KEYS = frozenset({'beta', 'l_max', 'polygon'})


def _point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= _GEOM_EPS * _GEOM_EPS:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _point_on_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float, eps: float = _GEOM_EPS) -> bool:
    return _point_to_segment_distance(px, py, ax, ay, bx, by) <= eps


def _cross(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_properly_or_touch_intersect(
    a1: tuple[float, float], a2: tuple[float, float],
    b1: tuple[float, float], b2: tuple[float, float],
    eps: float = _GEOM_EPS,
) -> bool:
    o1 = _cross(a1[0], a1[1], a2[0], a2[1], b1[0], b1[1])
    o2 = _cross(a1[0], a1[1], a2[0], a2[1], b2[0], b2[1])
    o3 = _cross(b1[0], b1[1], b2[0], b2[1], a1[0], a1[1])
    o4 = _cross(b1[0], b1[1], b2[0], b2[1], a2[0], a2[1])
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    return (
        _point_on_segment(b1[0], b1[1], a1[0], a1[1], a2[0], a2[1], eps)
        or _point_on_segment(b2[0], b2[1], a1[0], a1[1], a2[0], a2[1], eps)
        or _point_on_segment(a1[0], a1[1], b1[0], b1[1], b2[0], b2[1], eps)
        or _point_on_segment(a2[0], a2[1], b1[0], b1[1], b2[0], b2[1], eps)
    )


def polygon_signed_area(polygon) -> float:
    """Shoelace signed area (>0 CCW, <0 CW)."""
    n = len(polygon)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def validate_polygon(polygon) -> list[tuple[float, float]]:
    """Strictly validate a simple polygon (CW or CCW). Raises ValueError on defect."""
    if not isinstance(polygon, (list, tuple)) or len(polygon) < 3:
        raise ValueError('polygon must have at least 3 vertices')
    pts: list[tuple[float, float]] = []
    for v in polygon:
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError('each polygon vertex must be a 2-element coordinate pair')
        x, y = float(v[0]), float(v[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError('polygon coordinates must be finite')
        pts.append((x, y))
    # Reject duplicate consecutive vertices (including closing duplicate) & degenerate edges
    n = len(pts)
    for i in range(n):
        p1, p2 = pts[i], pts[(i + 1) % n]
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) <= _GEOM_EPS:
            raise ValueError('polygon contains duplicate consecutive vertices or zero-length edge')
    # Reject duplicate non-consecutive vertices
    if len({(round(x, 9), round(y, 9)) for x, y in pts}) < n:
        raise ValueError('polygon contains duplicate vertices')
    if abs(polygon_signed_area(pts)) <= 1e-6:
        raise ValueError('polygon must have nonzero area')
    # Reject self-intersections between non-adjacent edges
    for i in range(n):
        a1, a2 = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or j == (i + 1) % n or i == (j + 1) % n:
                continue
            b1, b2 = pts[j], pts[(j + 1) % n]
            if _segments_properly_or_touch_intersect(a1, a2, b1, b2):
                raise ValueError('polygon is self-intersecting')
    return pts


def point_in_polygon(x: float, y: float, polygon, include_boundary: bool = True) -> bool:
    """Consistent ray-casting point-in-polygon test with explicit boundary policy.

    Closed-polygon policy (default ``include_boundary=True``): ANY point lying on
    ANY edge or vertex returns True consistently regardless of edge orientation.
    """
    n = len(polygon)
    if n < 3 or not (math.isfinite(x) and math.isfinite(y)):
        return False
    for i in range(n):
        ax, ay = polygon[i]
        bx, by = polygon[(i + 1) % n]
        if _point_on_segment(x, y, ax, ay, bx, by):
            return include_boundary
    inside = False
    for i in range(n):
        p1x, p1y = polygon[i]
        p2x, p2y = polygon[(i + 1) % n]
        # Half-open vertical interval check strictly excludes horizontal edges
        if (p1y > y) != (p2y > y):
            xinters = p1x + (y - p1y) * (p2x - p1x) / (p2y - p1y)
            if x < xinters:
                inside = not inside
    return inside


def signed_distance_to_polygon(x: float, y: float, polygon) -> float:
    """Signed distance to polygon boundary (>0 inside, 0 on boundary, <0 outside)."""
    n = len(polygon)
    if n < 3 or not (math.isfinite(x) and math.isfinite(y)):
        return float('-inf')
    min_d = min(
        _point_to_segment_distance(x, y, polygon[i][0], polygon[i][1], polygon[(i + 1) % n][0], polygon[(i + 1) % n][1])
        for i in range(n)
    )
    if min_d <= _GEOM_EPS:
        return 0.0
    return min_d if point_in_polygon(x, y, polygon, include_boundary=True) else -min_d


def _segment_intersection_params(
    p0: tuple[float, float], p1: tuple[float, float],
    e0: tuple[float, float], e1: tuple[float, float],
) -> list[float]:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ex, ey = e1[0] - e0[0], e1[1] - e0[1]
    denom = dx * ey - dy * ex
    if abs(denom) > _GEOM_EPS:
        t = ((e0[0] - p0[0]) * ey - (e0[1] - p0[1]) * ex) / denom
        u = ((e0[0] - p0[0]) * dy - (e0[1] - p0[1]) * dx) / denom
        if -_GEOM_EPS <= t <= 1.0 + _GEOM_EPS and -_GEOM_EPS <= u <= 1.0 + _GEOM_EPS:
            return [max(0.0, min(1.0, t))]
        return []
    # Parallel / collinear overlap: project edge endpoints onto segment
    len_sq = dx * dx + dy * dy
    if len_sq <= _GEOM_EPS * _GEOM_EPS:
        return []
    if abs(_cross(p0[0], p0[1], p1[0], p1[1], e0[0], e0[1])) > _GEOM_EPS * math.sqrt(len_sq):
        return []
    out = []
    for vx, vy in (e0, e1):
        t = ((vx - p0[0]) * dx + (vy - p0[1]) * dy) / len_sq
        if -_GEOM_EPS <= t <= 1.0 + _GEOM_EPS:
            out.append(max(0.0, min(1.0, t)))
    return out


def segment_in_polygon(
    x1: float, y1: float, x2: float, y2: float, polygon, include_boundary: bool = True,
) -> bool:
    """Exact containment of the entire closed segment [(x1,y1), (x2,y2)] in ``polygon``.

    Splits the segment at EVERY intersection parameter t in [0, 1] with every
    polygon edge and verifies every sub-segment midpoint (plus both endpoints)
    lies inside the polygon. Immune to narrow concave notches regardless of
    sampling resolution.
    """
    if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
        return False
    n = len(polygon)
    if n < 3:
        return False
    if not point_in_polygon(x1, y1, polygon, include_boundary=include_boundary):
        return False
    if not point_in_polygon(x2, y2, polygon, include_boundary=include_boundary):
        return False
    p0, p1 = (x1, y1), (x2, y2)
    params = [0.0, 1.0]
    for i in range(n):
        e0, e1 = polygon[i], polygon[(i + 1) % n]
        params.extend(_segment_intersection_params(p0, p1, e0, e1))
    params.sort()
    # Deduplicate close parameters
    uniq = [params[0]]
    for t in params[1:]:
        if t - uniq[-1] > 1e-8:
            uniq.append(t)
    for i in range(len(uniq) - 1):
        tm = 0.5 * (uniq[i] + uniq[i + 1])
        mx = x1 + (x2 - x1) * tm
        my = y1 + (y2 - y1) * tm
        if not point_in_polygon(mx, my, polygon, include_boundary=include_boundary):
            return False
    return True


def rotated_footprint_corners(
    x: float, y: float, yaw: float,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
) -> list[tuple[float, float]]:
    """Return 4 world-frame corners of the rotated URDF footprint rectangle."""
    xmin, xmax, ymin, ymax = bounds
    c, s = math.cos(yaw), math.sin(yaw)
    local = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    return [(x + lx * c - ly * s, y + lx * s + ly * c) for lx, ly in local]


def footprint_in_polygon(
    x: float, y: float, yaw: float, polygon,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
    include_boundary: bool = True,
) -> bool:
    """Exact containment of the rotated rectangular footprint in ``polygon``."""
    corners = rotated_footprint_corners(x, y, yaw, bounds)
    for i in range(4):
        c1, c2 = corners[i], corners[(i + 1) % 4]
        if not segment_in_polygon(c1[0], c1[1], c2[0], c2[1], polygon, include_boundary=include_boundary):
            return False
    return True


def footprint_signed_distance(
    x: float, y: float, yaw: float, polygon,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
) -> float:
    """Conservative signed distance of the rotated footprint to ``polygon`` boundary."""
    corners = rotated_footprint_corners(x, y, yaw, bounds)
    if not footprint_in_polygon(x, y, yaw, polygon, bounds=bounds, include_boundary=True):
        # Negative magnitude = max penetration depth of corners (or 0 edge crossing)
        dists = [signed_distance_to_polygon(cx, cy, polygon) for cx, cy in corners]
        return min(dists) if min(dists) < 0.0 else -1e-6
    n = len(polygon)
    # Exact min distance between footprint edges and polygon edges (plus vertices)
    min_d = float('inf')
    for i in range(4):
        c1, c2 = corners[i], corners[(i + 1) % 4]
        for j in range(n):
            e1, e2 = polygon[j], polygon[(j + 1) % n]
            min_d = min(
                min_d,
                _point_to_segment_distance(c1[0], c1[1], e1[0], e1[1], e2[0], e2[1]),
                _point_to_segment_distance(e1[0], e1[1], c1[0], c1[1], c2[0], c2[1]),
            )
    return min_d


def swept_footprint_in_polygon(
    x1: float, y1: float, x2: float, y2: float, yaw: float, polygon,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
    include_boundary: bool = True,
) -> bool:
    """Verify the swept rectangular footprint translated at heading ``yaw`` from
    ``(x1, y1)`` to ``(x2, y2)`` remains completely inside ``polygon``."""
    c_start = rotated_footprint_corners(x1, y1, yaw, bounds)
    c_end = rotated_footprint_corners(x2, y2, yaw, bounds)
    if not footprint_in_polygon(x1, y1, yaw, polygon, bounds=bounds, include_boundary=include_boundary):
        return False
    if not footprint_in_polygon(x2, y2, yaw, polygon, bounds=bounds, include_boundary=include_boundary):
        return False
    for a, b in zip(c_start, c_end):
        if not segment_in_polygon(a[0], a[1], b[0], b[1], polygon, include_boundary=include_boundary):
            return False
    return True


def evaluate_trajectory_containment(
    samples: list[dict],
    polygon_timeline: list[tuple[float, list[tuple[float, float]], int]],
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
) -> dict:
    """Evaluate actual measured source-stamped poses against the polygon active at each timestamp.

    Distinguishes:
      - ``update_induced_exclusions``: inside -> outside transition on a polygon version change
      - ``movement_induced_crossings``: inside -> outside transition under the SAME polygon version
    """
    if not samples or not polygon_timeline:
        return {
            'sample_count': len(samples),
            'min_signed_clearance_m': None,
            'max_excursion_m': None,
            'duration_outside_s': 0.0,
            'boundary_intersection_events': 0,
            'update_induced_exclusions': 0,
            'movement_induced_crossings': 0,
            'all_samples_contained': False,
            'outside_samples': 0,
        }
    tl = sorted(polygon_timeline, key=lambda item: float(item[0]))
    active_idx = 0
    min_d = float('inf')
    max_exc = 0.0
    outside_n = 0
    dur_out = 0.0
    crossings = 0
    upd_excl = 0
    mov_cross = 0
    prev_inside: bool | None = None
    prev_t: float | None = None
    prev_ver: int | None = None
    for s in samples:
        t = float(s['sim_t_s'])
        x = float(s['x'])
        y = float(s['y'])
        yaw = float(s.get('yaw', 0.0))
        while active_idx + 1 < len(tl) and float(tl[active_idx + 1][0]) <= t:
            active_idx += 1
        poly = tl[active_idx][1]
        ver = int(tl[active_idx][2])
        if not (math.isfinite(t) and math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
            outside_n += 1
            prev_inside = False
            prev_t = t
            prev_ver = ver
            continue
        sd = footprint_signed_distance(x, y, yaw, poly, bounds=bounds)
        inside = sd >= 0.0
        min_d = min(min_d, sd)
        if not inside:
            outside_n += 1
            max_exc = max(max_exc, -sd)
            if prev_t is not None and prev_inside is False and t >= prev_t:
                dur_out += (t - prev_t)
        if prev_inside is not None and inside != prev_inside:
            crossings += 1
            if prev_inside and not inside:
                if prev_ver is not None and ver != prev_ver:
                    upd_excl += 1
                else:
                    mov_cross += 1
        prev_inside = inside
        prev_t = t
        prev_ver = ver
    return {
        'sample_count': len(samples),
        'min_signed_clearance_m': round(min_d, 5) if math.isfinite(min_d) else None,
        'max_excursion_m': round(max_exc, 5),
        'duration_outside_s': round(dur_out, 4),
        'boundary_intersection_events': crossings,
        'update_induced_exclusions': upd_excl,
        'movement_induced_crossings': mov_cross,
        'all_samples_contained': outside_n == 0,
        'outside_samples': outside_n,
    }


def polygon_centroid(polygon):
    """Vertex-mean centroid (robust for the convex sector polygons used here)."""
    n = len(polygon)
    if n == 0:
        return (0.0, 0.0)
    cx = sum(p[0] for p in polygon) / n
    cy = sum(p[1] for p in polygon) / n
    return (cx, cy)


def reshape_flat_polygon(flat):
    """Convert a flat ``[x0, y0, x1, y1, ...]`` list into ``[(x0, y0), ...]``.

    Accepts an already-paired list unchanged. Raises ``ValueError`` on odd length
    or malformed entries.
    """
    if not isinstance(flat, (list, tuple)):
        raise ValueError('polygon must be a list')
    if not flat:
        return []
    if isinstance(flat[0], (list, tuple)):
        out = []
        for p in flat:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise ValueError('each polygon vertex must have 2 coordinates')
            out.append((float(p[0]), float(p[1])))
        return out
    if len(flat) % 2 != 0:
        raise ValueError('Flat polygon must have an even number of values')
    return [(float(flat[i]), float(flat[i + 1])) for i in range(0, len(flat), 2)]


# ── Configuration & result types ────────────────────────────────────────────
@dataclass
class SBLPConfig:
    max_linear_vel: float = 1.5
    max_angular_vel: float = 0.6
    levy_beta: float = 1.8          # exponent in P(l) ~ l^(-beta), 1 < beta <= 3
    # l_min MUST exceed 2 * r_min (r_min = max_linear/max_angular) so that every
    # Lévy waypoint lies outside the UGV's minimum turning circle. With the
    # defaults above, r_min = 2.5 m, so l_min >= 5 m; 8 m adds safety margin.
    l_min: float = 8.0
    l_max: float = 60.0
    waypoint_tolerance: float = 2.0
    # Watchdog: if a waypoint isn't reached in this many seconds, regenerate a
    # new one. Prevents residual unreachability traps.
    waypoint_timeout_s: float = 30.0
    max_rejection_attempts: int = 50
    # Correlated random walk: heading changes drawn from a wrapped normal
    # centered at 0 with std deviation ``turn_sigma_rad``. Larger sigma ->
    # closer to a pure (isotropic) Lévy flight; smaller sigma -> straighter
    # paths. A ~90° std keeps the walk exploratory but Ackermann-friendly.
    turn_sigma_rad: float = 1.4
    # Occasional isotropic reorientation to guarantee full-plane coverage
    # (this preserves the mathematical Lévy character over long horizons).
    reorient_probability: float = 0.05
    # Terrain gating: reject candidate waypoints whose terrain traversal cost
    # (in [0, 1], 1 = lethal) exceeds this threshold. Only applied when a
    # terrain-cost function is provided to SBLPCore.
    terrain_cost_threshold: float = 0.7
    terrain_path_resolution_m: float = 1.0
    # Default patrol sector: 200 x 150 m rectangle centered on the odom origin.
    geofence_polygon: list = field(
        default_factory=lambda: [(-100.0, -75.0), (100.0, -75.0),
                                 (100.0, 75.0), (-100.0, 75.0)])
    # Rotated vehicle FULL collision bounds in base_footprint frame (includes rgb_camera x_max=+0.700)
    footprint_bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS
    # Task 55/56 TA-SBLP (opt-in; False preserves exact original Task 54 behavior & RNG stream!)
    enable_terrain_aware_sblp: bool = False
    terrain_candidate_pool_size: int = 8
    terrain_risk_lambda: float = 4.0
    terrain_uniform_mix: float = 0.10
    terrain_max_candidate_draws: int = 64
    terrain_enable_swept_footprint: bool = True
    terrain_enable_directional_risk: bool = True
    terrain_enable_approach_exit: bool = True
    terrain_enable_local_obs_overlay: bool = False
    terrain_enable_traversal_memory: bool = False
    terrain_enable_length_conditioned_selection: bool = False
    terrain_reject_infeasible_initial_arc: bool = False
    terrain_enable_manoeuvre_aware_departure: bool = False
    terrain_allow_reverse_departure: bool = False
    terrain_risk_weight: float = 0.24
    terrain_heading_weight: float = 0.18
    terrain_roughness_weight: float = 0.10
    terrain_clearance_weight: float = 0.10
    terrain_exit_weight: float = 0.12


@dataclass
class Waypoint:
    x: float
    y: float
    yaw: float
    source: str          # "levy_flight" | "ta_levy_flight" | "recovery"
    attempts: int        # rejection-sampler iterations used
    step_len: float      # drawn Lévy step length (m)
    turn_angle: float    # heading change from current yaw (rad)
    rejection_reasons: dict = field(default_factory=dict)
    terrain_gate_result: str = 'NOT_CONFIGURED'
    ta_audit: dict = field(default_factory=dict)


# ── SBLP core ───────────────────────────────────────────────────────────────
class NoValidWaypoint(RuntimeError):
    """No checked waypoint is available; the caller should hold and retry."""


class SBLPCore:
    def __init__(self, config: SBLPConfig | None = None,
                 rng: random.Random | None = None,
                 terrain_cost_fn=None,
                 terrain_feature_map=None,
                 select_rng: random.Random | None = None,
                 traversal_memory=None):
        """``terrain_cost_fn(x, y) -> float in [0, 1]`` (1 = lethal), optional."""
        self.cfg = config or SBLPConfig()
        self.rng = rng or random.Random()
        self.select_rng = select_rng or random.Random(135792468)
        self.terrain_cost_fn = terrain_cost_fn
        self.terrain_feature_map = terrain_feature_map
        self.traversal_memory = traversal_memory
        # Runtime-mutable fields (stretched by Base Station micro-bursts).
        self.beta = float(self.cfg.levy_beta)
        self.l_max = float(self.cfg.l_max)
        self.polygon = validate_polygon(reshape_flat_polygon(self.cfg.geofence_polygon))

    def _terrain_ok(self, x: float, y: float) -> bool:
        """True if terrain at (x, y) is traversable (or no cost fn is set)."""
        if self.terrain_cost_fn is None:
            return True
        try:
            return is_cost_traversable(float(self.terrain_cost_fn(x, y)), float(self.cfg.terrain_cost_threshold))
        except Exception:
            return False

    def _route_check_detail(self, x, y, tx, ty, target_yaw: float | None = None) -> tuple[bool, str]:
        """Detailed geometric + footprint + terrain eligibility check for candidate routes.

        Distinguishes:
          1. Center-point containment (`center_outside`)
          2. Terminal rotated footprint containment (`terminal_footprint_outside`)
          3. Direct-segment geometric eligibility (`segment_outside`)
          4. Swept corridor footprint eligibility (`swept_footprint_outside`)
          5. Terrain cost gate (`terrain_lethal`)

        Note: this validates candidate eligibility only, not physical containment
        along the actual APF obstacle-avoidance trajectory.
        """
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(tx) and math.isfinite(ty)):
            return False, 'non_finite_input'
        if target_yaw is not None and not math.isfinite(target_yaw):
            return False, 'non_finite_input'
        seg_yaw = math.atan2(ty - y, tx - x) if math.hypot(tx - x, ty - y) > _GEOM_EPS else 0.0
        eff_yaw = seg_yaw if target_yaw is None else target_yaw
        bounds = self.cfg.footprint_bounds

        if not point_in_polygon(tx, ty, self.polygon):
            return False, 'center_outside'
        if not footprint_in_polygon(tx, ty, eff_yaw, self.polygon, bounds=bounds):
            return False, 'terminal_footprint_outside'
        started_inside = point_in_polygon(x, y, self.polygon)
        if started_inside:
            if not segment_in_polygon(x, y, tx, ty, self.polygon):
                return False, 'segment_outside'
            # Exact swept corridor check when start pose can align with segment heading
            # without leaving the polygon; also check interior half-width corridor along
            # the segment to reject narrow bottlenecks regardless of start wall proximity.
            if footprint_in_polygon(x, y, seg_yaw, self.polygon, bounds=bounds):
                if not swept_footprint_in_polygon(x, y, tx, ty, seg_yaw, self.polygon, bounds=bounds):
                    return False, 'swept_footprint_outside'
            else:
                half_w = max(abs(bounds[2]), abs(bounds[3]))
                seg_len = math.hypot(tx - x, ty - y)
                if seg_len > max(abs(bounds[0]), abs(bounds[1])):
                    n_s = max(2, math.ceil(seg_len / max(0.25, half_w * 0.5)))
                    for i in range(1, n_s):
                        px = x + (tx - x) * i / n_s
                        py = y + (ty - y) * i / n_s
                        if signed_distance_to_polygon(px, py, self.polygon) < half_w - _GEOM_EPS:
                            return False, 'swept_footprint_outside'
        if not self._terrain_ok(tx, ty):
            return False, 'terrain_lethal'
        spacing = self.cfg.terrain_path_resolution_m
        if spacing > 0:
            n = max(1, math.ceil(math.hypot(tx - x, ty - y) / spacing))
            for i in range(1, n):
                px, py = x + (tx - x) * i / n, y + (ty - y) * i / n
                if not self._terrain_ok(px, py):
                    return False, 'terrain_lethal'
        return True, 'ok'

    def _route_ok(self, x, y, tx, ty, target_yaw: float | None = None) -> bool:
        """Check exact geometric, rotated footprint, AND sampled terrain eligibility."""
        ok, _ = self._route_check_detail(x, y, tx, ty, target_yaw=target_yaw)
        return ok

    # ── Lévy sampling ────────────────────────────────────────────────────
    def sample_levy_step(self) -> float:
        """Draw a step length from P(l) ~ l^(-beta) via inverse-transform.

        For a Pareto tail with exponent ``beta`` and minimum ``l_min``:
            l = l_min * u^(-1 / (beta - 1)),   u ~ Uniform(0, 1),
        truncated at ``l_max``.
        """
        if self.beta <= 1.0:
            # Degenerate exponent: fall back to a uniform draw in [l_min, l_max].
            return self.rng.uniform(self.cfg.l_min, self.l_max)
        u = self.rng.uniform(1e-3, 1.0 - 1e-3)
        step = self.cfg.l_min * (u ** (-1.0 / (self.beta - 1.0)))
        return min(step, self.l_max)

    def sample_turn_angle(self) -> float:
        """Draw a heading change for a *correlated* Lévy walk.

        Real foraging trajectories are not isotropic: consecutive step
        directions are correlated (the animal doesn't teleport around).
        Using a wrapped-normal turn distribution respects the UGV's Ackermann
        kinematics while preserving the heavy-tailed step length that makes
        the walk Lévy. An occasional isotropic reorientation restores full
        angular coverage over long horizons.
        """
        if self.rng.random() < self.cfg.reorient_probability:
            return self.rng.uniform(-math.pi, math.pi)
        d = self.rng.gauss(0.0, self.cfg.turn_sigma_rad)
        return math.atan2(math.sin(d), math.cos(d))  # wrap to [-pi, pi]

    def _generate_waypoint_ta(
        self, x: float, y: float, yaw: float,
        *,
        local_obs_points_world=None,
        local_obs_age_s=None,
        sim_t_s: float | None = None,
    ) -> Waypoint:
        """Task 56 P5–P9: Full-provenance TA-SBLP with live local obstacles, memory,
        length-conditioned exploration preservation, and ZERO proposal truncation!"""
        from sblp_planner.terrain_route_evaluator import RouteEvalConfig, evaluate_route
        from sblp_planner.terrain_traversability import TraversabilityConfig

        tcfg = TraversabilityConfig(
            lethal_cost_threshold=float(self.cfg.terrain_cost_threshold),
            w_long_slope=max(0.0, float(self.cfg.terrain_risk_weight)),
            w_cross_slope=max(0.0, float(self.cfg.terrain_heading_weight)),
            w_roughness=max(0.0, float(self.cfg.terrain_roughness_weight)),
            w_bottleneck=max(0.0, float(self.cfg.terrain_clearance_weight)),
            w_exit=max(0.0, float(self.cfg.terrain_exit_weight)),
        )
        # Detect if robot currently sits inside/grazing a lethal raster pixel (Task 56 P0.3/P0.4!)
        cur_occupied = not self._terrain_ok(x, y)
        rcfg = RouteEvalConfig(
            trav=tcfg,
            footprint_bounds=self.cfg.footprint_bounds,
            enable_swept_footprint=bool(self.cfg.terrain_enable_swept_footprint),
            enable_directional_risk=bool(self.cfg.terrain_enable_directional_risk),
            enable_kinematic_approach=bool(self.cfg.terrain_enable_approach_exit),
            enable_kinematic_exit=bool(self.cfg.terrain_enable_approach_exit),
            enable_local_obs_overlay=bool(self.cfg.terrain_enable_local_obs_overlay),
            allow_occupied_start_escape=cur_occupied,
            reject_infeasible_initial_arc=bool(self.cfg.terrain_reject_infeasible_initial_arc),
            enable_manoeuvre_aware_departure=bool(self.cfg.terrain_enable_manoeuvre_aware_departure),
            allow_reverse_departure=bool(self.cfg.terrain_allow_reverse_departure),
        )
        pool_target = max(1, int(self.cfg.terrain_candidate_pool_size))
        max_draws = max(pool_target, int(self.cfg.terrain_max_candidate_draws))
        lam = max(0.0, float(self.cfg.terrain_risk_lambda))
        umix = max(0.0, min(1.0, float(self.cfg.terrain_uniform_mix)))

        reasons: dict[str, int] = {}
        eligible: list[dict] = []
        proposals: list[dict] = []

        for draw_idx in range(1, max_draws + 1):
            step = self.sample_levy_step()
            turn = self.sample_turn_angle()
            heading = yaw + turn
            cx = x + step * math.cos(heading)
            cy = y + step * math.sin(heading)
            ok_geo, r_geo = self._route_check_detail(x, y, cx, cy, target_yaw=heading)
            # If escaping an occupied start cell, allow only if geometry is ok and endpoint is strictly traversable!
            if (not ok_geo) and not (cur_occupied and r_geo == 'terrain_lethal' and self._terrain_ok(cx, cy)):
                reasons[r_geo] = reasons.get(r_geo, 0) + 1
                proposals.append({
                    'i': draw_idx, 'l': round(step, 3), 'turn': round(turn, 4),
                    'xy': [round(cx, 3), round(cy, 3)], 'eligible': False, 'reason': r_geo, 'risk': 1.0,
                })
                continue
            mem_pen = 0.0
            if self.cfg.terrain_enable_traversal_memory and self.traversal_memory is not None and sim_t_s is not None:
                mem_pen = self.traversal_memory.directional_penalty(x, y, heading, sim_t_s)
            ev = evaluate_route(
                self.terrain_feature_map, self.polygon, x, y, yaw, cx, cy, heading,
                cfg=rcfg, local_obs_points_world=local_obs_points_world,
                local_obs_age_s=local_obs_age_s, memory_penalty=mem_pen,
            )
            if not ev['eligible']:
                r_ta = str(ev['reason'])
                reasons[r_ta] = reasons.get(r_ta, 0) + 1
                proposals.append({
                    'i': draw_idx, 'l': round(step, 3), 'turn': round(turn, 4),
                    'xy': [round(cx, 3), round(cy, 3)], 'eligible': False, 'reason': r_ta, 'risk': 1.0,
                })
                continue
            rec = {'i': draw_idx, 'step': step, 'turn': turn, 'heading': heading, 'x': cx, 'y': cy, 'ev': ev, 'risk': float(ev['risk'])}
            eligible.append(rec)
            proposals.append({
                'i': draw_idx, 'l': round(step, 3), 'turn': round(turn, 4),
                'xy': [round(cx, 3), round(cy, 3)], 'eligible': True, 'reason': 'ok',
                'risk': round(float(ev['risk']), 4), 'cls': ev.get('class'),
                'turn_deg': ev.get('approach_turn_deg'), 'exit_ok': ev.get('exit_ok_frac'),
                'mem_pen': ev.get('memory_penalty'), 'obs_st': ev.get('local_obs_status'),
            })
            if len(eligible) >= pool_target:
                break

        if not eligible:
            err = NoValidWaypoint(f'TA-SBLP candidate exhaustion after {max_draws} draws (start_occ={cur_occupied}, {reasons})')
            err.proposals = proposals  # Task 58 P0.17: preserve full exhausted pool!
            err.reasons = dict(reasons)
            raise err

        # Optional length-conditioned weighting (P8): prevent short steps from dominating solely via shorter exposure!
        n_el = len(eligible)
        if self.cfg.terrain_enable_length_conditioned_selection and n_el >= 2:
            # Mildly offset risk by relative step-length bin to preserve long Lévy steps (>=20 m / >=40 m)
            min_r = min(c['risk'] for c in eligible)
            exps = [math.exp(-lam * (c['risk'] - min_r)) * (1.0 + 0.015 * min(c['step'], 40.0)) for c in eligible]
        else:
            min_r = min(c['risk'] for c in eligible)
            exps = [math.exp(-lam * (c['risk'] - min_r)) for c in eligible]
        z_sum = sum(exps) or 1.0
        probs = [(1.0 - umix) * (e / z_sum) + umix * (1.0 / n_el) for e in exps]

        u_sel = self.select_rng.random()
        acc = 0.0
        chosen_idx = n_el - 1
        for k, pr in enumerate(probs):
            acc += pr
            if u_sel <= acc:
                chosen_idx = k
                break
        ch = eligible[chosen_idx]
        audit = {
            'pool_target': pool_target, 'pool_eligible': n_el, 'draws_used': len(proposals),
            'risk_lambda': lam, 'uniform_mix': umix, 'u_sel': round(u_sel, 8),
            'start_occupied_escape': cur_occupied,
            'selected_draw_i': ch['i'], 'selected_risk': round(ch['risk'], 6),
            'selected_prob': round(probs[chosen_idx], 8), 'selected_class': ch['ev'].get('class'),
            'selected_approach_turn_deg': ch['ev'].get('approach_turn_deg'),
            'selected_exit_ok_frac': ch['ev'].get('exit_ok_frac'),
            'selected_local_obs_status': ch['ev'].get('local_obs_status'),
            'selected_memory_penalty': ch['ev'].get('memory_penalty'),
            'probs': [round(p, 8) for p in probs],
            'proposals': proposals,  # Task 56/57: ZERO truncation — ALL draws preserved!
        }
        return Waypoint(
            ch['x'], ch['y'], ch['heading'], 'ta_levy_flight',
            len(proposals), ch['step'], ch['turn'],
            rejection_reasons=reasons, terrain_gate_result='TA_PASS', ta_audit=audit,
        )

    def generate_waypoint(
        self, x: float, y: float, yaw: float,
        *,
        local_obs_points_world=None,
        local_obs_age_s=None,
        sim_t_s: float | None = None,
    ) -> Waypoint:
        """Rejection-sample the next geo-fenced, footprint-aware Lévy waypoint."""
        if self.cfg.enable_terrain_aware_sblp and self.terrain_feature_map is not None:
            return self._generate_waypoint_ta(
                x, y, yaw,
                local_obs_points_world=local_obs_points_world,
                local_obs_age_s=local_obs_age_s,
                sim_t_s=sim_t_s,
            )
        attempts = 0
        reasons: dict[str, int] = {}
        t_gate = 'PASS' if self.terrain_cost_fn is not None else 'NOT_CONFIGURED'
        for attempts in range(1, self.cfg.max_rejection_attempts + 1):
            step = self.sample_levy_step()
            turn = self.sample_turn_angle()
            heading = yaw + turn
            cx = x + step * math.cos(heading)
            cy = y + step * math.sin(heading)
            ok, reason = self._route_check_detail(x, y, cx, cy, target_yaw=heading)
            if ok:
                return Waypoint(
                    cx, cy, heading, 'levy_flight',
                    attempts, step, turn,
                    rejection_reasons=reasons,
                    terrain_gate_result=t_gate,
                )
            reasons[reason] = reasons.get(reason, 0) + 1

        # Rejection sampling exhausted → recover toward centroid ONLY if it is meaningfully far
        # (> waypoint_tolerance) AND satisfies full rotated-footprint + terrain checks.
        cent_x, cent_y = polygon_centroid(self.polygon)
        dist_to_centroid = math.hypot(cent_x - x, cent_y - y)
        rec_heading = math.atan2(cent_y - y, cent_x - x)
        rec_step = min(self.cfg.l_min * 2.0, dist_to_centroid)
        rec_x = x + rec_step * math.cos(rec_heading)
        rec_y = y + rec_step * math.sin(rec_heading)
        if rec_step < 0.1 or rec_step <= self.cfg.waypoint_tolerance:
            reasons['recovery_trivial_step'] = reasons.get('recovery_trivial_step', 0) + 1
            raise NoValidWaypoint(f'No traversable sector waypoint or non-trivial recovery segment ({reasons})')
        ok_rec, r_rec = self._route_check_detail(x, y, rec_x, rec_y, target_yaw=rec_heading)
        if not ok_rec:
            reasons[f'recovery_{r_rec}'] = reasons.get(f'recovery_{r_rec}', 0) + 1
            raise NoValidWaypoint(f'No traversable sector waypoint or valid recovery footprint ({reasons})')
        return Waypoint(
            rec_x, rec_y, rec_heading, 'recovery',
            attempts, rec_step, 0.0,
            rejection_reasons=reasons,
            terrain_gate_result=t_gate,
        )

    # ── Navigation ───────────────────────────────────────────────────────
    def distance_to(self, x: float, y: float, target) -> float:
        return math.hypot(target[0] - x, target[1] - y)

    def reached(self, x: float, y: float, target, tol: float | None = None) -> bool:
        tol = self.cfg.waypoint_tolerance if tol is None else tol
        return self.distance_to(x, y, target) < tol

    def pure_pursuit(self, x: float, y: float, yaw: float, target):
        """Continuous-curvature Ackermann steering toward ``target``.

        Returns ``(linear_vel, angular_vel)`` with graceful slowdown near the
        waypoint and angular velocity clamped to the platform limit.
        """
        dx = target[0] - x
        dy = target[1] - y
        dist = math.hypot(dx, dy)

        speed = self.cfg.max_linear_vel
        slow_zone = self.cfg.waypoint_tolerance * 2.5
        if dist < slow_zone:
            speed = max(0.3, self.cfg.max_linear_vel * (dist / slow_zone))

        # Transform target into body frame; curvature = 2*y_local / d^2.
        cos_y = math.cos(-yaw)
        sin_y = math.sin(-yaw)
        y_local = dx * sin_y + dy * cos_y
        curvature = (2.0 * y_local) / (dist * dist) if dist > 0.1 else 0.0

        angular = speed * curvature
        angular = max(-self.cfg.max_angular_vel,
                      min(self.cfg.max_angular_vel, angular))
        return speed, angular

    # ── Micro-burst parameter stretching ─────────────────────────────────
    def apply_micro_burst(self, payload) -> dict:
        """Atomically validate and apply a Base Station micro-burst (dict or JSON string).

        Defect G2 fix: validates ALL keys, types, finiteness, bounds, polygon
        simplicity, and l_max >= l_min BEFORE mutating any runtime field. A
        rejected update leaves the previous configuration completely unchanged.
        """
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, dict):
            raise ValueError('micro-burst payload must be a JSON object')

        unknown = set(payload.keys()) - _ALLOWED_MICRO_BURST_KEYS
        if unknown:
            raise ValueError(f'unsupported micro-burst keys: {sorted(unknown)}')

        new_beta = self.beta
        new_l_max = self.l_max
        new_polygon = self.polygon
        applied: dict = {}

        if 'beta' in payload:
            raw_b = payload['beta']
            if isinstance(raw_b, bool) or not isinstance(raw_b, (int, float)):
                raise ValueError('beta must be a numeric scalar')
            cand_b = float(raw_b)
            if not math.isfinite(cand_b) or cand_b <= 1.0:
                raise ValueError('beta must be finite and > 1.0')
            new_beta = cand_b
            applied['beta'] = cand_b

        if 'l_max' in payload:
            raw_l = payload['l_max']
            if isinstance(raw_l, bool) or not isinstance(raw_l, (int, float)):
                raise ValueError('l_max must be a numeric scalar')
            cand_l = float(raw_l)
            if not math.isfinite(cand_l) or cand_l <= 0.0:
                raise ValueError('l_max must be finite and positive')
            if cand_l < self.cfg.l_min:
                raise ValueError(f'l_max ({cand_l}) must be >= l_min ({self.cfg.l_min})')
            new_l_max = cand_l
            applied['l_max'] = cand_l

        if 'polygon' in payload:
            if not isinstance(payload['polygon'], list):
                raise ValueError('polygon must be a list')
            cand_poly = validate_polygon(reshape_flat_polygon(payload['polygon']))
            new_polygon = cand_poly
            applied['polygon_vertices'] = len(cand_poly)

        # Commit atomically ONLY after every validation has succeeded
        self.beta = new_beta
        self.l_max = new_l_max
        self.polygon = new_polygon
        return applied
