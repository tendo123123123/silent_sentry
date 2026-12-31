"""Task 50 M2 regression tests:
- Bounded SBLP failure recovery state machine (P0.7, P3.1-P3.4)
- Separation of stochastic vs recovery goal successes
- Baseline vs candidate behavior on 20 consecutive aborts
- Watchdog P5.2 reversal false-positive fix & reset_for_new_goal() semantics
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from sblp_planner.sblp_session import SBLPSessionManager, SessionState
from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, TerminationReasonV3, WatchdogConfigV3


def _run_goal(sm: SBLPSessionManager, x: float, y: float, status: str, t0: float, *, est_xy=None, goal_kind="stochastic"):
    rec = sm.begin_goal(x, y, 10.0, "recovery" if goal_kind == "recovery" else "levy_flight", t0, goal_kind=goal_kind)
    assert rec is not None
    sm.on_goal_response(True, t0, action_uuid=f"uuid_{rec.seq}")
    return sm.on_goal_result(status, t0 + 4.0, est_xy=est_xy)


def test_one_isolated_abort_recovers_cleanly():
    sm = SBLPSessionManager("s1", 42, enable_failure_recovery=True, max_consecutive_aborts=3)
    _run_goal(sm, 10.0, 0.0, "ABORTED", 0.0, est_xy=(0.0, 0.0))
    assert sm.state == SessionState.ACTIVE and sm.consecutive_aborts == 1
    _run_goal(sm, 12.0, 0.0, "SUCCEEDED", 5.0, est_xy=(12.0, 0.0))
    assert sm.consecutive_aborts == 0 and sm.local_cluster_aborts == 0
    assert sm.recovery_summary()["stochastic_succeeded"] == 1


def test_three_consecutive_aborts_enter_recovery_pending():
    sm = SBLPSessionManager("s1", 42, enable_failure_recovery=True, max_consecutive_aborts=3)
    for k in range(3):
        _run_goal(sm, 10.0 + k, 0.0, "ABORTED", k * 5.0, est_xy=(0.1 * k, 0.0))
    assert sm.state == SessionState.RECOVERY_PENDING
    assert not sm.can_dispatch()
    assert sm.can_dispatch_recovery()


def test_twenty_consecutive_aborts_baseline_vs_candidate():
    base = SBLPSessionManager("base", 42, enable_failure_recovery=False)
    for k in range(20):
        _run_goal(base, 10.0, 0.0, "ABORTED", k * 5.0, est_xy=(0.0, 0.0))
    assert base.state == SessionState.ACTIVE
    assert base.max_consecutive_aborts_seen == 20
    assert base.recovery_summary()["safe_hold_entered"] is False

    cand = SBLPSessionManager("cand", 42, enable_failure_recovery=True, max_consecutive_aborts=3, max_recovery_attempts=2)
    for k in range(3):
        _run_goal(cand, 10.0, 0.0, "ABORTED", k * 5.0, est_xy=(0.0, 0.0))
    assert cand.state == SessionState.RECOVERY_PENDING
    _run_goal(cand, -8.0, 0.0, "ABORTED", 20.0, est_xy=(0.0, 0.0), goal_kind="recovery")
    assert cand.state == SessionState.RECOVERY_PENDING
    _run_goal(cand, 0.0, 8.0, "ABORTED", 30.0, est_xy=(0.0, 0.0), goal_kind="recovery")
    assert cand.state == SessionState.SAFE_HOLD
    assert cand.in_safe_hold and not cand.can_dispatch() and not cand.can_dispatch_recovery()
    assert cand.begin_goal(5.0, 5.0, 10.0, "levy_flight", 40.0) is None
    assert cand.recovery_summary()["max_consecutive_aborts_seen"] == 5  # 3 stochastic + 2 recovery aborts -> bounded SAFE_HOLD
    assert cand.recovery_summary()["recovery_attempts"] == 2
    assert cand.recovery_summary()["safe_hold_entered"] is True


def test_repeated_aborts_with_meaningful_progress_reset_cluster():
    sm = SBLPSessionManager("s1", 42, enable_failure_recovery=True, max_consecutive_aborts=3, local_cluster_radius_m=2.0)
    _run_goal(sm, 10.0, 0.0, "ABORTED", 0.0, est_xy=(0.0, 0.0))
    assert sm.local_cluster_aborts == 1
    _run_goal(sm, 20.0, 0.0, "ABORTED", 10.0, est_xy=(10.0, 0.0))
    assert sm.local_cluster_aborts == 1  # displaced 10 m > 2 m radius


def test_successful_recovery_not_counted_as_stochastic_success():
    sm = SBLPSessionManager("s1", 42, enable_failure_recovery=True, max_consecutive_aborts=3, recovery_progress_m=2.0)
    for k in range(3):
        _run_goal(sm, 10.0, 0.0, "ABORTED", k * 5.0, est_xy=(0.0, 0.0))
    _run_goal(sm, -8.0, 0.0, "SUCCEEDED", 20.0, est_xy=(-7.5, 0.0), goal_kind="recovery")
    assert sm.state == SessionState.ACTIVE
    summ = sm.recovery_summary()
    assert summ["successful_recoveries"] == 1
    assert summ["recovery_succeeded"] == 1
    assert summ["stochastic_succeeded"] == 0


def test_recovery_insufficient_progress_triggers_retry_or_hold():
    sm = SBLPSessionManager("s1", 42, enable_failure_recovery=True, max_consecutive_aborts=3, max_recovery_attempts=1, recovery_progress_m=2.0)
    for k in range(3):
        _run_goal(sm, 10.0, 0.0, "ABORTED", k * 5.0, est_xy=(0.0, 0.0))
    _run_goal(sm, -8.0, 0.0, "SUCCEEDED", 20.0, est_xy=(0.5, 0.0), goal_kind="recovery")
    assert sm.state == SessionState.SAFE_HOLD
    assert sm.recovery_summary()["successful_recoveries"] == 0
    assert sm.recovery_summary()["failed_recoveries"] == 1


def test_terminate_during_recovery_is_irreversible():
    sm = SBLPSessionManager("s1", 42, enable_failure_recovery=True, max_consecutive_aborts=3)
    for k in range(3):
        _run_goal(sm, 10.0, 0.0, "ABORTED", k * 5.0, est_xy=(0.0, 0.0))
    rec = sm.begin_goal(-8.0, 0.0, 10.0, "recovery", 20.0, goal_kind="recovery")
    sm.on_goal_response(True, 20.0, action_uuid="u_rec")
    should_cancel, st = sm.request_terminate("operator", 21.0)
    assert should_cancel and st == "TERMINATING"
    sm.on_goal_result("CANCELED", 22.0, est_xy=(0.0, 0.0))
    assert sm.state == SessionState.TERMINATED
    assert not sm.can_dispatch() and not sm.can_dispatch_recovery()


def test_watchdog_ignores_brief_reversal_and_catches_sustained_oscillation():
    wd = SimulationWatchdogV3(WatchdogConfigV3(
        max_wall_duration_s=100.0, max_sim_duration_s=100.0,
        immobilization_window_s=60.0, oscillation_window_s=15.0,
        oscillation_min_span_m=0.30, max_reversals_without_progress=3,
        oscillation_min_elapsed_s=10.0, startup_grace_s=1.0,
    ))
    # Brief 1.5s maneuver with 2 reversals MUST NOT false-trip!
    for i, v in enumerate([0.2, -0.15, 0.2, 0.2]):
        st = wd.update(TelemetrySampleV3(wall_s=float(i)*0.5, sim_s=float(i)*0.5, gt_x=0.02*i, gt_y=0.0, gt_yaw=0.0, cmd_v=v, cmd_w=0.0, telemetry_seq=i+1))
        assert not st.terminated
    # Sustained 12s oscillation inside <0.30m MUST trip!
    tripped = False
    for k in range(4, 32):
        v = 0.2 if (k % 2 == 0) else -0.2
        st = wd.update(TelemetrySampleV3(wall_s=float(k)*0.5, sim_s=float(k)*0.5, gt_x=0.05 if k % 2 == 0 else 0.0, gt_y=0.0, gt_yaw=0.0, cmd_v=v, cmd_w=0.0, telemetry_seq=k+1))
        if st.terminated and st.reason == TerminationReasonV3.OSCILLATING_NO_PROGRESS:
            tripped = True
            break
    assert tripped
    # reset_for_new_goal clears motion verdict, NOT safety-critical MISSING_TELEMETRY
    wd.reset_for_new_goal()
    assert not wd.status.terminated
    wd.force_terminate(TerminationReasonV3.MISSING_TELEMETRY, "lost", 50.0, 50.0)
    wd.reset_for_new_goal()
    assert wd.status.terminated and wd.status.reason == TerminationReasonV3.MISSING_TELEMETRY
