"""Unit tests for Task 55 TA-SBLP modules:
- terrain_features (synthetic slopes, ridges, depressions, steps, NaN, DEM header loader)
- terrain_traversability (directional uphill/downhill/cross-slope, UNKNOWN, hard limits)
- terrain_route_evaluator (P0.7 swept footprint, P0.8 diagonal, boundary touch, neg coords, exit/approach)
- SBLPCore backward compatibility (disabled == exact baseline RNG sequence) & TA-SBLP selection + exhaustion
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest

from sblp_planner.sblp_core import NoValidWaypoint, SBLPConfig, SBLPCore
from sblp_planner.sblp_terrain import TerrainCostmap
from sblp_planner.terrain_features import build_terrain_feature_map, load_dem_bin
from sblp_planner.terrain_route_evaluator import RouteEvalConfig, evaluate_route, swept_footprint_cells
from sblp_planner.terrain_traversability import CLASS_INF, CLASS_UNK, TraversabilityConfig, compute_point_risk


def _flat_fmap(size: int = 40, origin: float = -20.0, lethal_cells: list[tuple[int, int]] | None = None, flip_y: bool = False):
    g = np.full((size, size), 255.0, dtype=np.float32)
    for r, c in (lethal_cells or []):
        g[r, c] = 0.0
    tm = TerrainCostmap(g, origin, origin, 1.0, flip_y=flip_y)
    return build_terrain_feature_map(tm, np.zeros((size, size), dtype=np.float32), lethal_threshold=0.80)


def test_p07_swept_footprint_catches_lateral_lethal_overlap():
    # origin=-20, res=1, flip_y=False -> world [5,6]x[1,2] is row=21, col=25
    fm = _flat_fmap(40, -20.0, lethal_cells=[(21, 25)], flip_y=False)
    ev = evaluate_route(fm, [(-20, -20), (20, -20), (20, 20), (-20, 20)], 0.0, 0.8, 0.0, 10.0, 0.8, 0.0)
    assert not ev["eligible"]
    assert ev["reason"] == "terrain_lethal_footprint"


def test_p08_diagonal_swept_footprint_catches_missed_cell():
    # origin=-20, res=1, flip_y=False -> world [5,6]x[4,5] is row=24, col=25
    fm = _flat_fmap(40, -20.0, lethal_cells=[(24, 25)], flip_y=False)
    ev = evaluate_route(fm, [(-20, -20), (20, -20), (20, 20), (-20, 20)], 0.1, 0.07, math.pi / 4.0, 8.1, 8.07, math.pi / 4.0)
    assert not ev["eligible"]
    assert ev["reason"] == "terrain_lethal_footprint"


def test_boundary_touch_semantics():
    cells_no, _ = swept_footprint_cells(0.0, 0.595, 5.0, 0.595, 0.0, origin_x=0.0, origin_y=0.0, res=1.0, h=20, w=20, flip_y=False, boundary_touch_is_hit=False)
    assert not any(r == 1 for r, _c in cells_no)
    cells_yes, _ = swept_footprint_cells(0.0, 0.595, 5.0, 0.595, 0.0, origin_x=0.0, origin_y=0.0, res=1.0, h=20, w=20, flip_y=False, boundary_touch_is_hit=True)
    assert any(r == 1 for r, _c in cells_yes)


def test_nan_dem_always_unknown_never_free():
    tm = TerrainCostmap(np.full((20, 20), 255.0, dtype=np.float32), -10.0, -10.0, 1.0, flip_y=False)
    z = np.zeros((20, 20), dtype=np.float32)
    z[10, 10] = float("nan")
    fm = build_terrain_feature_map(tm, z)
    pr = compute_point_risk(fm.sample_at(0.5, 0.5, 0.0))
    assert pr["class"] == CLASS_UNK and pr["hard_reject"]
    ev = evaluate_route(fm, [(-10, -10), (10, -10), (10, 10), (-10, 10)], -3.0, 0.5, 0.0, 3.0, 0.5, 0.0)
    assert not ev["eligible"] and ev["reason"] == "terrain_unknown_nan"


def test_directional_uphill_vs_downhill_vs_cross_slope():
    xs, _ys = np.meshgrid(np.arange(20, dtype=np.float32), np.arange(20, dtype=np.float32))
    tm = TerrainCostmap(np.full((20, 20), 255.0, dtype=np.float32), 0.0, 0.0, 1.0, flip_y=False)
    fm = build_terrain_feature_map(tm, 0.3 * xs)  # ~16.7 deg east uphill
    r_up = compute_point_risk(fm.sample_at(10.5, 10.5, 0.0))
    r_dn = compute_point_risk(fm.sample_at(10.5, 10.5, math.pi))
    r_cs = compute_point_risk(fm.sample_at(10.5, 10.5, math.pi / 2.0))
    assert r_up["risk"] > r_dn["risk"] > 0.0
    assert r_cs["components"]["cross_slope_risk"] > 0.9


def test_backward_compatibility_disabled_ta_sblp_exact_match():
    poly = [(-100.0, -100.0), (100.0, -100.0), (100.0, 100.0), (-100.0, 100.0)]
    fm = _flat_fmap(220, -110.0)
    c_base = SBLPCore(SBLPConfig(geofence_polygon=poly, enable_terrain_aware_sblp=False), rng=random.Random(42), terrain_cost_fn=fm.costmap.cost_at)
    c_off = SBLPCore(SBLPConfig(geofence_polygon=poly, enable_terrain_aware_sblp=False), rng=random.Random(42), terrain_cost_fn=fm.costmap.cost_at, terrain_feature_map=fm)
    for _ in range(8):
        w1 = c_base.generate_waypoint(0.0, 0.0, 0.0)
        w2 = c_off.generate_waypoint(0.0, 0.0, 0.0)
        assert (w1.x, w1.y, w1.yaw, w1.source) == (w2.x, w2.y, w2.yaw, w2.source)


def test_ta_sblp_deterministic_and_emits_audit():
    poly = [(-100.0, -100.0), (100.0, -100.0), (100.0, 100.0), (-100.0, 100.0)]
    fm = _flat_fmap(220, -110.0)
    cfg = SBLPConfig(geofence_polygon=poly, enable_terrain_aware_sblp=True, terrain_candidate_pool_size=8, terrain_risk_lambda=4.0)
    c1 = SBLPCore(cfg, rng=random.Random(99), terrain_cost_fn=fm.costmap.cost_at, terrain_feature_map=fm, select_rng=random.Random(123))
    c2 = SBLPCore(cfg, rng=random.Random(99), terrain_cost_fn=fm.costmap.cost_at, terrain_feature_map=fm, select_rng=random.Random(123))
    w1 = c1.generate_waypoint(0.0, 0.0, 0.0)
    w2 = c2.generate_waypoint(0.0, 0.0, 0.0)
    assert w1.source == "ta_levy_flight"
    assert (w1.x, w1.y, w1.yaw) == (w2.x, w2.y, w2.yaw)
    assert w1.ta_audit["pool_eligible"] == 8
    assert abs(sum(w1.ta_audit["probs"]) - 1.0) < 1e-3


def test_ta_sblp_exhaustion_raises_no_unchecked_centroid():
    # Box surrounded by lethal cells -> MUST raise NoValidWaypoint!
    g = np.zeros((40, 40), dtype=np.float32)
    g[19:21, 19:21] = 255.0
    tm = TerrainCostmap(g, -20.0, -20.0, 1.0, flip_y=False)
    fm = build_terrain_feature_map(tm, np.zeros((40, 40), dtype=np.float32))
    cfg = SBLPConfig(geofence_polygon=[(-15, -15), (15, -15), (15, 15), (-15, 15)], enable_terrain_aware_sblp=True, terrain_max_candidate_draws=12)
    core = SBLPCore(cfg, rng=random.Random(7), terrain_cost_fn=tm.cost_at, terrain_feature_map=fm)
    with pytest.raises(NoValidWaypoint):
        core.generate_waypoint(0.0, 0.0, 0.0)


def test_load_dem_bin_real_map():
    dem_p = Path(__file__).resolve().parents[2] / "bot_navigation/maps/synthetic_dem.bin"
    if not dem_p.exists():
        pytest.skip("synthetic_dem.bin not found")
    d = load_dem_bin(dem_p)
    assert d.shape == (300, 900)
    assert np.all(np.isfinite(d))
    assert float(d.max()) > 40.0
