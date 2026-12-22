"""Deterministic unit tests for SBLP session termination & lifecycle state machine."""

from sblp_planner.sblp_session import SBLPSessionManager, SessionState


def test_idle_termination_blocks_future_dispatch():
    sm = SBLPSessionManager(session_id='s42', seed=42)
    should_cancel, state = sm.request_terminate('budget_reached', 120.0)
    assert not should_cancel
    assert state == SessionState.TERMINATED.value
    assert not sm.can_dispatch()
    assert sm.begin_goal(10.0, 0.0, 10.0, 'levy_flight', 121.0) is None
    # Idempotent repeated terminate
    sc2, st2 = sm.request_terminate('duplicate_stop', 122.0)
    assert not sc2
    assert st2 == SessionState.TERMINATED.value
    assert sm.terminate_reason == 'budget_reached'


def test_terminate_with_accepted_goal_cancels_and_does_not_restart():
    sm = SBLPSessionManager(session_id='s101', seed=101)
    rec = sm.begin_goal(-15.7, 0.5, 15.8, 'levy_flight', 1.0)
    assert rec is not None and rec.status == 'DISPATCHED'
    resp = sm.on_goal_response(True, 1.05, action_uuid='aabbccdd')
    assert not resp['cancel_immediately'] and resp['attach_result_cb']
    assert rec.status == 'ACCEPTED' and rec.action_uuid == 'aabbccdd'

    should_cancel, state = sm.request_terminate('session_end', 120.0)
    assert should_cancel
    assert state == SessionState.TERMINATING.value
    assert not sm.can_dispatch()

    # Repeated terminate while waiting for cancel ack must not double-cancel
    sc2, st2 = sm.request_terminate('session_end_repeat', 120.5)
    assert not sc2 and st2 == SessionState.TERMINATING.value

    # Cancel acknowledgment transitions to TERMINATED and forbids new goals
    fin = sm.on_goal_result('CANCELED', 120.8, remaining_m=8.1, map_dist_m=10.1, recoveries=0)
    assert fin is not None and fin.status == 'CANCELED'
    assert sm.state == SessionState.TERMINATED
    assert not sm.can_dispatch()
    assert sm.begin_goal(-27.6, 11.2, 20.7, 'levy_flight', 121.0) is None


def test_terminate_while_goal_pending_cancels_on_late_accept():
    sm = SBLPSessionManager(session_id='s2026', seed=2026)
    rec = sm.begin_goal(20.0, 10.0, 22.36, 'levy_flight', 5.0)
    assert rec is not None

    should_cancel, state = sm.request_terminate('early_stop', 5.02)
    assert not should_cancel  # no accepted handle yet
    assert state == SessionState.TERMINATING.value

    # Late acceptance arrives after terminate was requested
    resp = sm.on_goal_response(True, 5.10, action_uuid='deadbeef')
    assert resp['cancel_immediately'] and resp['attach_result_cb']
    assert sm.state == SessionState.TERMINATING
    assert not sm.can_dispatch()

    sm.on_goal_result('CANCELED', 5.30)
    assert sm.state == SessionState.TERMINATED
    assert sm.begin_goal(30.0, 0.0, 10.0, 'levy_flight', 6.0) is None


def test_terminate_while_goal_pending_with_late_reject():
    sm = SBLPSessionManager(session_id='s7', seed=7)
    sm.begin_goal(5.0, 5.0, 7.07, 'levy_flight', 1.0)
    sm.request_terminate('stop', 1.05)
    resp = sm.on_goal_response(False, 1.10)
    assert resp['rejected'] and not resp['cancel_immediately']
    assert sm.state == SessionState.TERMINATED
    assert sm.history[0].status == 'REJECTED'
    assert not sm.can_dispatch()


def test_cancel_single_goal_keeps_session_active():
    sm = SBLPSessionManager(session_id='s99', seed=99)
    rec1 = sm.begin_goal(10.0, 0.0, 10.0, 'levy_flight', 1.0)
    sm.on_goal_response(True, 1.02, action_uuid='1111')
    assert sm.request_cancel_goal('goal_timeout', 50.0)
    assert sm.state == SessionState.ACTIVE  # NOT terminated!
    sm.on_goal_result('CANCELED', 50.2, remaining_m=4.0, map_dist_m=4.2)
    assert sm.state == SessionState.ACTIVE
    assert sm.can_dispatch()
    rec2 = sm.begin_goal(20.0, 5.0, 11.18, 'levy_flight', 51.0)
    assert rec2 is not None and rec2.wp_id != rec1.wp_id
    assert len(sm.history) == 2


def test_late_result_callback_cannot_restart_terminated_session():
    sm = SBLPSessionManager(session_id='s5', seed=5)
    sm.begin_goal(10.0, 10.0, 14.14, 'levy_flight', 1.0)
    sm.on_goal_response(True, 1.05, action_uuid='2222')
    sm.request_terminate('shutdown', 2.0)
    sm.on_goal_result('SUCCEEDED', 2.2)
    assert sm.state == SessionState.TERMINATED
    # Stray duplicate callback
    assert sm.on_goal_result('CANCELED', 2.5) is None
    assert sm.state == SessionState.TERMINATED
    assert not sm.can_dispatch()
