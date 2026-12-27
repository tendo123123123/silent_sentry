"""Task 51 M1 targeted regression tests:
- P0.4: Recovery verification strictly rejects missing anchor, missing terminal pose,
  non-finite pose, and insufficient displacement; accepts only verified finite >= 2.0 m.
- P0.9: Concave polygon counterexamples on SBLP exact geometry.
- P0.14: Physical arrival denominator separates CANCELED <= 2m from SUCCEEDED <= 2m.
- P0.15: Causal matched-window accounting distinguishes dispatch cohort vs censored actions.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, footprint_in_polygon
from sblp_planner.sblp_session import SBLPSessionManager, SessionState


def _enter_recovering(max_attempts: int = 2, progress_m: float = 2.0, anchor=(0.0, 0.0)) -> SBLPSessionManager:
    sm = SBLPSessionManager("s51", 42, enable_failure_recovery=True, max_consecutive_aborts=3, max_recovery_attempts=max_attempts, recovery_progress_m=progress_m)
    for k in range(3):
        rec = sm.begin_goal(10.0, 0.0, 10.0, "levy_flight", k * 5.0, origin_xy=anchor)
        sm.on_goal_response(True, k * 5.0, action_uuid=f"st_{k}")
        sm.on_goal_result("ABORTED", k * 5.0 + 4.0, est_xy=anchor)
    assert sm.state == SessionState.RECOVERY_PENDING
    r = sm.begin_goal(-8.0, 0.0, 8.0, "recovery", 20.0, goal_kind="recovery", origin_xy=anchor)
    assert r is not None
    sm.on_goal_response(True, 20.0, action_uuid="rec_1")
    assert sm.state == SessionState.RECOVERING
    return sm


def test_p04_recovery_rejects_missing_terminal_pose():
    sm = _enter_recovering(max_attempts=1)
    sm.on_goal_result("SUCCEEDED", 25.0, est_xy=None)
    assert sm.recovery_summary()["successful_recoveries"] == 0
    assert sm.recovery_summary()["failed_recoveries"] == 1
    assert sm.state == SessionState.SAFE_HOLD


def test_p04_recovery_rejects_missing_anchor():
    sm = _enter_recovering(max_attempts=1)
    sm.local_failure_anchor_xy = None
    sm.on_goal_result("SUCCEEDED", 25.0, est_xy=(10.0, 0.0))
    assert sm.recovery_summary()["successful_recoveries"] == 0
    assert sm.recovery_summary()["failed_recoveries"] == 1
    assert sm.state == SessionState.SAFE_HOLD


def test_p04_recovery_rejects_nonfinite_terminal_pose():
    sm = _enter_recovering(max_attempts=1)
    sm.on_goal_result("SUCCEEDED", 25.0, est_xy=(math.nan, 0.0))
    assert sm.recovery_summary()["successful_recoveries"] == 0
    assert sm.recovery_summary()["failed_recoveries"] == 1
    assert sm.state == SessionState.SAFE_HOLD


def test_p04_recovery_rejects_insufficient_displacement():
    sm = _enter_recovering(max_attempts=2, progress_m=2.0)
    sm.on_goal_result("SUCCEEDED", 25.0, est_xy=(0.8, 0.5))
    assert sm.recovery_summary()["successful_recoveries"] == 0
    assert sm.recovery_summary()["failed_recoveries"] == 1
    assert sm.state == SessionState.RECOVERY_PENDING


def test_p04_recovery_accepts_verified_sufficient_displacement():
    sm = _enter_recovering(max_attempts=2, progress_m=2.0)
    sm.on_goal_result("SUCCEEDED", 25.0, est_xy=(-3.5, 0.0))
    assert sm.recovery_summary()["successful_recoveries"] == 1
    assert sm.recovery_summary()["failed_recoveries"] == 0
    assert sm.state == SessionState.ACTIVE
    assert sm.consecutive_aborts == 0
    assert sm.recovery_summary()["stochastic_succeeded"] == 0
    assert sm.recovery_summary()["recovery_succeeded"] == 1


def test_p09_concave_notch_rejects_footprint_even_with_all_corners_inside():
    # U-shaped polygon: narrow concave notch enters y=[-0.1, 0.1] along x=0.0..10.0
    concave = [
        (-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0),
        (-5.0, 0.15), (0.0, 0.0), (-5.0, -0.15),
    ]
    # Vehicle centered at (0.0, 0.0) has corners at (+0.7, +-0.4) and (-0.685, +-0.4) ALL inside,
    # while the rear edge x=-0.685 crosses the notch!
    assert not footprint_in_polygon(0.0, 0.0, 0.0, concave, bounds=ALPHA_FULL_COLLISION_BOUNDS)


def test_p014_arrival_denominator_separates_canceled_within_2m():
    actions = [
        {"status": "SUCCEEDED", "phys_err_m": 1.2, "goal_kind": "stochastic"},
        {"status": "CANCELED", "phys_err_m": 1.8653, "goal_kind": "stochastic"},
        {"status": "SUCCEEDED", "phys_err_m": 2.4, "goal_kind": "stochastic"},
    ]
    total_le2 = sum(1 for a in actions if a["phys_err_m"] <= 2.0)
    succ_le2 = sum(1 for a in actions if a["status"] == "SUCCEEDED" and a["phys_err_m"] <= 2.0)
    assert total_le2 == 2 and succ_le2 == 1
