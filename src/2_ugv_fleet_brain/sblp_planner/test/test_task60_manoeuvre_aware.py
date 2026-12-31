"""Task 60 P6/P7 unit tests: manoeuvre-aware departure, P0.18-P0.20 fixes, and recovery."""
from __future__ import annotations

import math
import numpy as np
import pytest

from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS
from sblp_planner.sblp_terrain import TerrainCostmap
from sblp_planner.terrain_features import TerrainFeatureMap, build_terrain_feature_map
from sblp_planner.terrain_route_evaluator import (
    RouteEvalConfig,
    evaluate_departure_primitives,
    evaluate_route,
)


def _flat_fmap(size: int = 80, res: float = 1.0, origin: float = -40.0) -> TerrainFeatureMap:
    tm = TerrainCostmap(np.full((size, size), 255.0, dtype=np.float64), origin, origin, res, flip_y=True)
    return build_terrain_feature_map(tm, np.zeros((size, size), dtype=np.float32), lethal_threshold=0.8)


_POLY = [(-35.0, -35.0), (35.0, -35.0), (35.0, 35.0), (-35.0, 35.0)]


def test_p018_curved_obstacle_caught_by_manoeuvre_aware_departure():
    """Place an obstacle ON the left R_min turning arc (well off the straight line)."""
    fmap = _flat_fmap()
    r = 3.36
    ang = 0.65
    # Exact point on left R_min arc centered at (0, r)
    ox = r * math.sin(ang)
    oy = r * (1.0 - math.cos(ang))
    obs = [(ox, oy), (ox + 0.05, oy), (ox, oy + 0.05)]
    # Goal at +90 deg so target_arc sweeps left through (ox, oy)
    cfg = RouteEvalConfig(
        enable_local_obs_overlay=True,
        enable_manoeuvre_aware_departure=True,
        reject_infeasible_initial_arc=True,
        footprint_bounds=ALPHA_FULL_COLLISION_BOUNDS,
    )
    prims = evaluate_departure_primitives(
        fmap, _POLY, 0.0, 0.0, 0.0, 0.0, 12.0,
        cfg=cfg, local_obs_points_world=obs, local_obs_age_s=0.1,
    )
    t_arc = next(p for p in prims if p["name"] == "target_arc")
    assert t_arc["status"] == "OBSERVED_BLOCKED"
    assert not t_arc["ok"]
    assert t_arc["core_hits"] >= 1


def test_p018_curved_obstacle_blocks_when_no_verified_fallback():
    """If target_arc is OBSERVED_BLOCKED and all other forward arcs also see obstacles, reject."""
    fmap = _flat_fmap()
    # Arc wall in front at radius 1.4..2.8 m spanning -1.4..+1.4 rad
    wall = []
    for a in np.linspace(-1.3, 1.3, 25):
        for rr in (1.4, 2.1, 2.8):
            wall.append((rr * math.cos(a), rr * math.sin(a)))
    cfg = RouteEvalConfig(
        enable_local_obs_overlay=True,
        enable_manoeuvre_aware_departure=True,
        allow_reverse_departure=False,
    )
    ev = evaluate_route(
        fmap, _POLY, 0.0, 0.0, 0.0, 0.0, 12.0,
        cfg=cfg, local_obs_points_world=wall, local_obs_age_s=0.1,
    )
    assert not ev["eligible"]
    assert ev["start_feasibility"] == "NO_FEASIBLE_TESTED_DEPARTURE"

    # Enabling reverse departure with clear rear returns unlocks reverse escape!
    wall_plus_rear = wall + [(-3.0, 0.0), (-4.0, 0.5), (-4.0, -0.5)]
    cfg_rev = RouteEvalConfig(
        enable_local_obs_overlay=True,
        enable_manoeuvre_aware_departure=True,
        allow_reverse_departure=True,
    )
    prims_rev = evaluate_departure_primitives(
        fmap, _POLY, 0.0, 0.0, 0.0, 0.0, 12.0,
        cfg=cfg_rev, local_obs_points_world=wall_plus_rear, local_obs_age_s=0.1,
    )
    rev_ok = [p for p in prims_rev if p["direction"] == "reverse" and p["status"] == "VERIFIED_FEASIBLE"]
    assert len(rev_ok) >= 1


@pytest.mark.parametrize(
    "obs,age,expected_obs",
    [
        ([], 0.1, "NO_RETURNS_OBSERVED"),
        ([(float("nan"), 0.0), (0.0, float("inf"))], 0.1, "NO_RETURNS_OBSERVED"),
        ([(-2.5, 0.0), (-3.0, 1.0)], 0.1, "NO_RETURNS_OBSERVED"),
        (None, 0.1, "UNAVAILABLE"),
        ([(3.5, 3.0)], 5.0, "STALE"),
    ],
)
def test_p019_non_evidence_never_returns_observed_free(obs, age, expected_obs):
    fmap = _flat_fmap()
    cfg = RouteEvalConfig(enable_local_obs_overlay=True, enable_manoeuvre_aware_departure=True)
    prims = evaluate_departure_primitives(
        fmap, _POLY, 0.0, 0.0, 0.0, 10.0, 0.0,
        cfg=cfg, local_obs_points_world=obs, local_obs_age_s=age,
    )
    st = next(p for p in prims if p["name"] == "straight_2.5m")
    assert st["obs_status"] == expected_obs
    assert st["status"] == "INSUFFICIENT_EVIDENCE"


def test_p020_endpoint_to_route_connectivity_checked():
    """Place a lethal terrain barrier between right_rmin_055 endpoint and target (12, 0)."""
    fmap = _flat_fmap()
    # In flip_y=True, row = h - 1 - iy where iy = floor((y - origin_y)/res)
    # Put lethal vertical wall at x in [4, 5], y in [-6, 6]
    for wx in range(4, 6):
        for wy in range(-6, 7):
            col = wx + 40
            iy = wy + 40
            row = 79 - iy
            fmap.cost[row, col] = 0.99
            fmap.traversable_mask[row, col] = False
            fmap.footprint_accessible_mask[row, col] = False
    cfg = RouteEvalConfig(enable_local_obs_overlay=True, enable_manoeuvre_aware_departure=True)
    prims = evaluate_departure_primitives(
        fmap, _POLY, 0.0, 0.0, 0.0, 12.0, 0.0,
        cfg=cfg, local_obs_points_world=[(8.0, 8.0)], local_obs_age_s=0.1,
    )
    st = next(p for p in prims if p["name"] == "straight_2.5m")
    assert not st["route_connected"]
    assert st["status"] == "ROUTE_DISCONNECTED"
    assert not st["ok"]


def test_p018_legacy_flag_preserves_frozen_t59_behavior():
    """Confirm enable_manoeuvre_aware_departure=False keeps legacy straight-only check untouched."""
    fmap = _flat_fmap()
    r = 3.36
    ang = 0.65
    ox = r * math.sin(ang)
    oy = r * (1.0 - math.cos(ang))
    cfg = RouteEvalConfig(
        enable_local_obs_overlay=True,
        enable_manoeuvre_aware_departure=False,
        reject_infeasible_initial_arc=True,
    )
    ev = evaluate_route(
        fmap, _POLY, 0.0, 0.0, 0.0, 0.0, 12.0,
        cfg=cfg, local_obs_points_world=[(ox, oy)], local_obs_age_s=0.1,
    )
    assert ev["eligible"] is True
    assert ev["local_obs_status"] == "OBSERVED_FREE"


def test_p7_sensor_supported_recovery_selects_clear_reverse_escape():
    """Verify P7 recovery rejects forward-blocked wall and selects verified reverse escape."""
    from sblp_planner.sblp_core import SBLPConfig, SBLPCore
    from sblp_planner.sblp_goal_generator import SBLPGoalGenerator

    fmap = _flat_fmap()
    wall = []
    for a in np.linspace(-1.3, 1.3, 25):
        for rr in (1.4, 2.1, 2.8):
            wall.append((rr * math.cos(a), rr * math.sin(a)))
    wall_plus_rear = wall + [(-3.0, 0.0), (-4.0, 0.5), (-4.0, -0.5)]

    dummy = object.__new__(SBLPGoalGenerator)
    dummy.core = SBLPCore(
        SBLPConfig(
            geofence_polygon=_POLY,
            terrain_enable_manoeuvre_aware_departure=True,
            terrain_allow_reverse_departure=True,
        ),
        terrain_cost_fn=lambda x, y: 0.0,
        terrain_feature_map=fmap,
    )
    dummy._recent_corridor = []
    dummy._failed_recovery_targets = []
    dummy._recovery_excl_radius_m = 2.5
    dummy._obs_points_world = wall_plus_rear
    dummy._obs_stamp_s = 10.0
    dummy._sim_now_s = lambda: 10.1
    wp = dummy._select_recovery_waypoint(0.0, 0.0, 0.0)
    assert wp is not None
    assert wp.source == "recovery_sensor_escape_rev"
    assert wp.x < -1.0  # genuinely moves backward out of the forward obstacle pocket!
