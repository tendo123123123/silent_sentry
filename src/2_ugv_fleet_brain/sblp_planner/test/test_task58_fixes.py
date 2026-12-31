#!/usr/bin/env python3
"""Task 58 P2-P4 targeted regression tests."""
from __future__ import annotations

import numpy as np

from sblp_planner.sblp_session import SBLPSessionManager, SessionState
from sblp_planner.sblp_terrain import TerrainCostmap
from sblp_planner.terrain_features import build_terrain_feature_map
from sblp_planner.terrain_route_evaluator import RouteEvalConfig, evaluate_route


def test_p012_curved_departure_intermediate_excursion_rejected():
    cm = TerrainCostmap(np.full((100, 100), 255.0, dtype=np.float32), -50.0, -50.0, 1.0)
    dem = np.zeros((100, 100), dtype=np.float32)
    fmap = build_terrain_feature_map(cm, dem, lethal_threshold=0.80)
    poly = [(-35.0, -40.0), (35.0, -40.0), (35.0, 0.0), (-35.0, 0.0)]
    cfg = RouteEvalConfig(enable_kinematic_exit=True, enable_kinematic_approach=True)
    ev = evaluate_route(fmap, poly, -8.391923024206541, -6.338347906836426, 0.575, 0.0, -0.9, 0.575, cfg=cfg)
    assert ev["eligible"] is True
    # Right-turn departure primitive (sgn=-1, dphi=1.15) MUST be rejected because mid footprint y=+0.1096 > 0.0!
    assert ev["exit_feasible_count"] == 0, f"Intermediate excursion accepted! ev={ev}"
    assert ev["terminal_exit_feasibility"] == "EXIT_BLOCKED"


def test_p09_exhaustion_recovery_anchor_succeeds():
    sess = SBLPSessionManager(session_id="t58_p09_fix", seed=1, enable_failure_recovery=True, max_recovery_attempts=2)
    # Missing anchor must be rejected cleanly
    assert sess.request_exhaustion_recovery("candidate_exhaustion", 10.0) is False
    assert sess.state == SessionState.ACTIVE
    # Explicit finite anchor succeeds and verifies progress cleanly!
    assert sess.request_exhaustion_recovery("candidate_exhaustion", 10.0, anchor_xy=(0.0, 0.0)) is True
    assert sess.state == SessionState.RECOVERY_PENDING
    assert sess.local_failure_anchor_xy == (0.0, 0.0)
    rec = sess.begin_goal(4.0, 0.0, 4.0, "recovery_diverse_radial", 10.1, goal_kind="recovery", origin_xy=(0.0, 0.0))
    assert rec is not None
    sess.on_goal_response(True, 10.2, "u1")
    sess.on_goal_result("SUCCEEDED", 20.0, est_xy=(4.0, 0.0))
    rs = sess.recovery_summary()
    assert rs["successful_recoveries"] == 1
    assert rs["failed_recoveries"] == 0
    assert sess.state == SessionState.ACTIVE


def test_p2_start_feasibility_labels():
    cm = TerrainCostmap(np.full((40, 40), 200.0, dtype=np.float32), -20.0, -20.0, 1.0)
    dem = np.zeros((40, 40), dtype=np.float32)
    fmap = build_terrain_feature_map(cm, dem, lethal_threshold=0.80)
    poly = [(-19.0, -19.0), (19.0, -19.0), (19.0, 19.0), (-19.0, 19.0)]
    cfg = RouteEvalConfig(enable_local_obs_overlay=True)
    e_unav = evaluate_route(fmap, poly, -8.0, 0.5, 0.0, 2.0, 0.5, cfg=cfg, local_obs_points_world=None, local_obs_age_s=None)
    assert e_unav["start_feasibility"] == "INSUFFICIENT_SENSOR_EVIDENCE"
    e_ok = evaluate_route(fmap, poly, -8.0, 0.5, 0.0, 2.0, 0.5, cfg=cfg, local_obs_points_world=[], local_obs_age_s=0.1)
    assert e_ok["start_feasibility"] == "VERIFIED_INITIAL_ARC"
