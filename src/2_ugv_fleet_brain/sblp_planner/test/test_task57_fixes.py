#!/usr/bin/env python3
"""Task 57 P2-P6 targeted regression tests."""
from __future__ import annotations

import math
import numpy as np

from sblp_planner.sblp_session import SBLPSessionManager, SessionState
from sblp_planner.sblp_terrain import TerrainCostmap
from sblp_planner.terrain_features import build_terrain_feature_map
from sblp_planner.terrain_route_evaluator import RouteEvalConfig, evaluate_route
from sblp_planner.traversal_memory import TraversalMemory


def _p08_fixture():
    cm = TerrainCostmap(np.full((40, 40), 65.0, dtype=np.float32), -20.0, -20.0, 1.0)
    dem = np.tile(np.arange(40, dtype=np.float32) * np.tan(np.deg2rad(19.0)), (40, 1))
    fmap = build_terrain_feature_map(cm, dem, lethal_threshold=0.80, detrended_roughness=True)
    poly = [(-19.0, -19.0), (19.0, -19.0), (19.0, 19.0), (-19.0, 19.0)]
    return fmap, poly


def test_p3_p08_monotonic_duplicate_cells():
    fmap, poly = _p08_fixture()
    cfg = RouteEvalConfig(enable_local_obs_overlay=True)
    rs = []
    for k in (0, 1, 2, 3):
        ev = evaluate_route(fmap, poly, -9.5, 0.5, 0.0, 0.5, 0.5, cfg=cfg, local_obs_points_world=[(-8.0, 0.5)] * k, local_obs_age_s=0.1)
        assert ev["eligible"] is True
        rs.append(float(ev["risk"]))
    assert rs[1] > rs[0], f"Adding 1 obstacle lowered risk! {rs}"
    assert rs[1] == rs[2] == rs[3], f"Duplicate points at same cell double-counted! {rs}"


def test_p3_distinct_occupied_cells_monotonic_and_infeasible():
    fmap, poly = _p08_fixture()
    cfg = RouteEvalConfig(enable_local_obs_overlay=True)
    pts = [(-8.0, 0.5), (-7.0, 0.5), (-6.0, 0.5)]
    e0 = evaluate_route(fmap, poly, -9.5, 0.5, 0.0, 0.5, 0.5, cfg=cfg, local_obs_points_world=[], local_obs_age_s=0.1)
    e1 = evaluate_route(fmap, poly, -9.5, 0.5, 0.0, 0.5, 0.5, cfg=cfg, local_obs_points_world=pts[:1], local_obs_age_s=0.1)
    e2 = evaluate_route(fmap, poly, -9.5, 0.5, 0.0, 0.5, 0.5, cfg=cfg, local_obs_points_world=pts[:2], local_obs_age_s=0.1)
    e3 = evaluate_route(fmap, poly, -9.5, 0.5, 0.0, 0.5, 0.5, cfg=cfg, local_obs_points_world=pts, local_obs_age_s=0.1)
    assert e0["risk"] < e1["risk"] < e2["risk"] < e3["risk"]
    assert e3["eligible"] is False and e3["reason"] == "local_obs_blocked"


def test_p3_order_independence():
    fmap, poly = _p08_fixture()
    cfg = RouteEvalConfig(enable_local_obs_overlay=True)
    p_fwd = [(-8.0, 0.5), (-7.0, 0.5)]
    p_rev = list(reversed(p_fwd))
    ef = evaluate_route(fmap, poly, -9.5, 0.5, 0.0, 0.5, 0.5, cfg=cfg, local_obs_points_world=p_fwd, local_obs_age_s=0.1)
    er = evaluate_route(fmap, poly, -9.5, 0.5, 0.0, 0.5, 0.5, cfg=cfg, local_obs_points_world=p_rev, local_obs_age_s=0.1)
    assert ef["risk"] == er["risk"]


def test_p2_exhaustion_recovery_state_machine_bounded():
    sess = SBLPSessionManager(session_id="t57_n3", seed=2801, enable_failure_recovery=True, max_recovery_attempts=2)
    assert sess.state == SessionState.ACTIVE
    # Previously begin_goal('recovery') returned None while ACTIVE!
    assert sess.begin_goal(1.0, 1.0, 4.0, "rec", 10.0, goal_kind="recovery") is None
    # Exhaustion attempt 1 (requires finite failure anchor!)
    assert sess.request_exhaustion_recovery("candidate_exhaustion", 12.0, anchor_xy=(0.0, 0.0)) is True
    assert sess.state == SessionState.RECOVERY_PENDING
    rec1 = sess.begin_goal(1.0, 1.0, 4.0, "recovery_diverse_radial", 12.1, goal_kind="recovery")
    assert rec1 is not None and sess.state == SessionState.RECOVERING
    sess.on_goal_response(True, 12.2, "uuid1")
    sess.on_goal_result("ABORTED", 20.0)
    assert sess.state == SessionState.RECOVERY_PENDING
    # Exhaustion attempt 2
    rec2 = sess.begin_goal(2.0, -1.0, 4.0, "recovery_diverse_radial", 21.0, goal_kind="recovery")
    assert rec2 is not None
    sess.on_goal_response(True, 21.1, "uuid2")
    sess.on_goal_result("ABORTED", 30.0)
    # Bounded -> SAFE_HOLD
    assert sess.state == SessionState.SAFE_HOLD
    assert sess.request_exhaustion_recovery("candidate_exhaustion", 35.0) is False


def test_p4_evidence_qualified_traversal_memory():
    tm = TraversalMemory()
    assert tm.record_failure(0.0, 0.0, 0.0, 10.0, "SUSPECTED_WHEEL_SPIN") is True
    assert tm.directional_penalty(0.0, 0.0, 0.0, 12.0) > 0.0
    assert tm.record_failure(100.0, 0.0, 0.0, 10.0, "CANCELED") is False
    assert tm.record_failure(100.0, 0.0, 0.0, 10.0, "LOCALIZATION_UNCERTAIN") is False
    assert tm.record_failure(100.0, 0.0, 0.0, 10.0, "STALE_SENSOR") is False
    assert tm.record_failure(100.0, 0.0, 0.0, 10.0, "UNKNOWN_FAILURE") is False
    assert tm.directional_penalty(100.0, 0.0, 0.0, 12.0) == 0.0


def test_p6_curved_departure_primitives():
    grid = np.full((40, 40), 200.0, dtype=np.float32)
    dem = np.zeros((40, 40), dtype=np.float32)
    poly = [(-19.0, -19.0), (19.0, -19.0), (19.0, 19.0), (-19.0, 19.0)]
    cfg = RouteEvalConfig(enable_kinematic_exit=True, enable_kinematic_approach=True)
    # Flat open: all 5 curved/straight departure primitives succeed
    f_open = build_terrain_feature_map(TerrainCostmap(grid.copy(), -20.0, -20.0, 1.0), dem, lethal_threshold=0.80)
    ev_open = evaluate_route(f_open, poly, -8.0, 0.5, 0.0, 0.5, 0.5, cfg=cfg)
    assert ev_open["eligible"] is True and ev_open["exit_feasible_count"] == 5
    # Lethal wall right in front of endpoint x in [2, 3] blocks straight departure while leaving turning arcs
    g_wall = grid.copy(); g_wall[:, 22:24] = 0.0
    f_wall = build_terrain_feature_map(TerrainCostmap(g_wall, -20.0, -20.0, 1.0), dem, lethal_threshold=0.80)
    ev_wall = evaluate_route(f_wall, poly, -8.0, 0.5, 0.0, 0.5, 0.5, cfg=cfg)
    assert ev_wall["eligible"] is True and ev_wall["exit_feasible_count"] < 5
