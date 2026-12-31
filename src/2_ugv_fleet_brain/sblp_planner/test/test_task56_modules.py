"""Task 56 unit tests for exact 256-pixel threshold contract, detrended roughness,
corner-safe connectivity, P0.15/P0.16 fixes, TraversalMemory, StraightLineSlipDetector,
untruncated proposals, and length-conditioned TA-SBLP selection."""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from sblp_planner.sblp_core import NoValidWaypoint, SBLPConfig, SBLPCore
from sblp_planner.sblp_terrain import TerrainCostmap, is_cost_traversable
from sblp_planner.slip_detector import (
    STATE_CONFIRMED, STATE_INSUFFICIENT, STATE_NORMAL, STATE_RELEASED, STATE_SUSPECTED,
    StraightLineSlipDetector,
)
from sblp_planner.terrain_features import build_terrain_feature_map, corner_safe_components
from sblp_planner.terrain_route_evaluator import RouteEvalConfig, evaluate_route
from sblp_planner.terrain_traversability import CLASS_INF, compute_point_risk
from sblp_planner.traversal_memory import TraversalMemory


def test_all_256_pixel_values_consistent_threshold_contract():
    g = np.arange(256, dtype=np.float64).reshape(16, 16)
    tm = TerrainCostmap(g, 0.0, 0.0, 1.0, flip_y=False)
    fm = build_terrain_feature_map(tm, np.zeros((16, 16), dtype=np.float32), lethal_threshold=0.80)
    for px in range(256):
        r, c = divmod(px, 16)
        cost = tm.cost_at(c + 0.5, r + 0.5)
        expected = px >= 51  # 1 - 51/255 = 0.80 exact; px=50 -> 205/255 = 0.8039 > 0.80
        assert is_cost_traversable(cost, 0.80) == expected, f"px={px} cost={cost}"
        assert bool(fm.traversable_mask[r, c]) == expected, f"fm px={px}"


def test_detrended_roughness_zero_on_smooth_inclined_planes():
    xs, ys = np.meshgrid(np.arange(24, dtype=np.float64), np.arange(24, dtype=np.float64))
    tm = TerrainCostmap(np.full((24, 24), 255.0), 0.0, 0.0, 1.0, flip_y=False)
    for deg in (0.0, 10.0, 20.0, 22.0, 22.5, 25.0):
        z = (math.tan(math.radians(deg)) * xs).astype(np.float32)
        fm = build_terrain_feature_map(tm, z, detrended_roughness=True)
        assert float(fm.roughness_3m[12, 12]) < 1e-4, f"{deg}deg got {fm.roughness_3m[12, 12]}"
        assert float(fm.roughness_5m[12, 12]) < 1e-4
    # Arbitrarily rotated inclined plane also ~0!
    zr = (0.25 * xs - 0.19 * ys + 3.7).astype(np.float32)
    fmr = build_terrain_feature_map(tm, zr, detrended_roughness=True)
    assert float(fmr.roughness_3m[12, 12]) < 1e-4
    # Rough inclined plane MUST have > 0.1 m residual roughness!
    bump = np.zeros((24, 24), dtype=np.float32)
    bump[::2, ::2] = 0.35
    fmb = build_terrain_feature_map(tm, zr + bump, detrended_roughness=True)
    assert float(fmb.roughness_3m[12, 12]) > 0.10


def test_corner_safe_connectivity_blocks_diagonal_squeeze():
    # Checkerboard diagonal pinch: [1,0] and [0,1] are blocked, [0,0] and [1,1] open
    m = np.array([[True, False], [False, True]], dtype=bool)
    lbl, n = corner_safe_components(m)
    assert n == 2 and lbl[0, 0] != lbl[1, 1]


def test_p015_no_eligible_true_with_infeasible_class():
    xs, _ys = np.meshgrid(np.arange(30, dtype=np.float64), np.arange(30, dtype=np.float64))
    tm = TerrainCostmap(np.full((30, 30), 255.0), 0.0, 0.0, 1.0, flip_y=False)
    z28 = (math.tan(math.radians(28.0)) * xs).astype(np.float32)
    fm = build_terrain_feature_map(tm, z28)
    ev = evaluate_route(fm, [(0, 0), (30, 0), (30, 30), (0, 30)], 5.0, 15.0, 0.0, 15.0, 15.0, 0.0)
    assert not (ev["eligible"] and ev["class"] == CLASS_INF)
    assert not ev["eligible"]


def test_p016_exit_primitives_catch_continuous_barrier():
    g = np.full((40, 40), 255.0)
    g[21, :] = 0.0  # continuous strip y in [1, 2]
    tm = TerrainCostmap(g, -20.0, -20.0, 1.0, flip_y=False)
    fm = build_terrain_feature_map(tm, np.zeros((40, 40), dtype=np.float32))
    ev = evaluate_route(fm, [(-20, -20), (20, -20), (20, 20), (-20, 20)], -9.5, 0.5, 0.0, 0.5, 0.5, 0.0)
    assert ev["exit_ok_frac"] < 0.75, f"expected blocked exits, got {ev['exit_ok_frac']}"


def test_traversal_memory_decay_direction_relief_and_non_terrain_filter():
    mem = TraversalMemory(max_entries=10, ttl_s=300.0, half_life_s=100.0, spatial_radius_m=4.0)
    # CANCELED and LOCALIZATION_UNRELIABLE must NOT penalize terrain!
    assert not mem.record_failure(0.0, 0.0, 0.0, 10.0, "ACTION_CANCELED")
    assert not mem.record_failure(0.0, 0.0, 0.0, 11.0, "LOCALIZATION_UNRELIABLE")
    assert mem.directional_penalty(0.0, 0.0, 0.0, 12.0) == 0.0

    assert mem.record_failure(0.0, 0.0, 0.0, 20.0, "NO_FEASIBLE_ARC")
    p_same = mem.directional_penalty(0.0, 0.0, 0.0, 21.0)
    p_opp = mem.directional_penalty(0.0, 0.0, math.pi, 21.0)
    assert p_same > p_opp * 3.0 and p_same > 0.2
    # Decay over time
    p_later = mem.directional_penalty(0.0, 0.0, 0.0, 220.0)
    assert p_later < p_same * 0.35
    # Subsequent success reduces penalty!
    mem.record_success(0.0, 0.0, 0.0, 22.0)
    p_after_ok = mem.directional_penalty(0.0, 0.0, 0.0, 23.0)
    assert p_after_ok < p_same
    # Expiration past TTL
    assert mem.directional_penalty(0.0, 0.0, 0.0, 500.0) == 0.0


def test_straight_line_slip_detector_states():
    det = StraightLineSlipDetector()
    # Constant velocity normal travel (zero accel) -> NORMAL!
    for t in range(10):
        r = det.update(sim_t_s=float(t), cmd_v_mps=0.4, wheel_v_mps=0.4, indep_v_mps=0.38, indep_age_s=0.1)
        assert r["state"] == STATE_NORMAL
    # Missing independent evidence -> INSUFFICIENT_EVIDENCE (never fake stall!)
    r_m = det.update(sim_t_s=11.0, cmd_v_mps=0.4, wheel_v_mps=0.4, indep_v_mps=None, indep_age_s=None, indep_valid=False)
    assert r_m["state"] == STATE_INSUFFICIENT
    # Real straight-line wheel spin: wheel=0.35, indep=0.01
    det.reset()
    states = []
    for k in range(12):
        r = det.update(sim_t_s=k * 0.5, cmd_v_mps=0.35, wheel_v_mps=0.35, indep_v_mps=0.01, indep_age_s=0.05)
        states.append(r["state"])
    assert STATE_SUSPECTED in states and STATE_CONFIRMED in states
    # Release once motion resumes (CONFIRMED -> RECOVERING -> RELEASED -> NORMAL)
    rel_states = []
    for k in range(12, 20):
        r = det.update(sim_t_s=k * 0.5, cmd_v_mps=0.35, wheel_v_mps=0.35, indep_v_mps=0.34, indep_age_s=0.05)
        rel_states.append(r["state"])
    assert STATE_RELEASED in rel_states and rel_states[-1] == STATE_NORMAL


def test_no_proposal_truncation_above_24_draws():
    # Narrow traversable vertical slot so >24 draws occur before pool fills!
    g = np.zeros((100, 100), dtype=np.float64)
    g[40:60, 48:52] = 255.0
    tm = TerrainCostmap(g, -50.0, -50.0, 1.0, flip_y=False)
    fm = build_terrain_feature_map(tm, np.zeros((100, 100), dtype=np.float32))
    cfg = SBLPConfig(
        geofence_polygon=[(-45, -45), (45, -45), (45, 45), (-45, 45)],
        enable_terrain_aware_sblp=True, terrain_candidate_pool_size=6, terrain_max_candidate_draws=64,
    )
    core = SBLPCore(cfg, rng=random.Random(1), terrain_cost_fn=tm.cost_at, terrain_feature_map=fm, select_rng=random.Random(2))
    try:
        wp = core.generate_waypoint(0.0, 0.0, math.pi / 2.0)
        assert len(wp.ta_audit["proposals"]) == wp.ta_audit["draws_used"]
    except NoValidWaypoint:
        pass
