"""Pure-Python SBLP session termination state machine & waypoint lifecycle tracker.

Guarantees:
  - Explicit separation between canceling a single Nav2 action and terminating
    the entire patrol session.
  - Once termination is requested (`TERMINATING` or `TERMINATED`), zero further
    waypoints can ever be generated or dispatched.
  - Pending goal requests, accepted goals, late callbacks, rejected goals, and
    repeated stop requests are handled deterministically without restarting a
    terminated session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SessionState(str, Enum):
    ACTIVE = 'ACTIVE'
    TERMINATING = 'TERMINATING'
    TERMINATED = 'TERMINATED'


@dataclass
class GoalLifecycle:
    wp_id: str
    seq: int
    x: float
    y: float
    step_len: float
    source: str
    gen_t_s: float
    action_uuid: str | None = None
    status: str = 'GENERATED'
    dispatch_t_s: float | None = None
    accept_t_s: float | None = None
    result_t_s: float | None = None
    cancel_requested_t_s: float | None = None
    cancel_reason: str | None = None
    remaining_m: float | None = None
    map_dist_m: float | None = None
    recoveries: int = 0

    def to_event(self, session_id: str, seed: int, event_name: str, sim_t_s: float) -> dict[str, Any]:
        return {
            'session_id': session_id,
            'seed': seed,
            'wp_id': self.wp_id,
            'seq': self.seq,
            'action_uuid': self.action_uuid,
            'event': event_name,
            'status': self.status,
            'sim_t_s': round(float(sim_t_s), 4),
            'x': round(float(self.x), 4),
            'y': round(float(self.y), 4),
            'step_len_m': round(float(self.step_len), 3),
            'source': self.source,
            'cancel_reason': self.cancel_reason,
            'remaining_m': self.remaining_m,
            'map_dist_m': self.map_dist_m,
            'recoveries': self.recoveries,
        }


@dataclass
class SBLPSessionManager:
    session_id: str
    seed: int
    state: SessionState = SessionState.ACTIVE
    seq: int = 0
    active_goal: GoalLifecycle | None = None
    goal_pending_response: bool = False
    cancel_requested: bool = False
    terminate_reason: str | None = None
    terminate_t_s: float | None = None
    history: list[GoalLifecycle] = field(default_factory=list)

    @property
    def is_terminating_or_terminated(self) -> bool:
        return self.state in (SessionState.TERMINATING, SessionState.TERMINATED)

    def can_dispatch(self) -> bool:
        return (
            self.state == SessionState.ACTIVE
            and self.active_goal is None
            and not self.goal_pending_response
        )

    def begin_goal(self, x: float, y: float, step_len: float, source: str, sim_t_s: float) -> GoalLifecycle | None:
        """Create and mark a new goal as DISPATCHED if session is ACTIVE and idle."""
        if not self.can_dispatch():
            return None
        self.seq += 1
        wp_id = f'{self.session_id}_w{self.seq:03d}'
        rec = GoalLifecycle(
            wp_id=wp_id,
            seq=self.seq,
            x=x,
            y=y,
            step_len=step_len,
            source=source,
            gen_t_s=sim_t_s,
            dispatch_t_s=sim_t_s,
            status='DISPATCHED',
        )
        self.active_goal = rec
        self.goal_pending_response = True
        self.cancel_requested = False
        self.history.append(rec)
        return rec

    def request_cancel_goal(self, reason: str, sim_t_s: float) -> bool:
        """Request cancellation of the *single active action* without terminating the session.

        Returns True if an accepted/active goal exists and should be canceled now.
        """
        if self.active_goal is None:
            return False
        if self.cancel_requested:
            return False
        self.cancel_requested = True
        self.active_goal.cancel_requested_t_s = sim_t_s
        self.active_goal.cancel_reason = reason
        return not self.goal_pending_response

    def request_terminate(self, reason: str, sim_t_s: float) -> tuple[bool, str]:
        """Idempotent session termination.

        Returns (should_cancel_active_handle, current_state_str).
        Once called, no future waypoint may ever be generated or dispatched.
        """
        if self.state == SessionState.TERMINATED:
            return False, self.state.value
        if self.state == SessionState.ACTIVE:
            self.terminate_reason = reason
            self.terminate_t_s = sim_t_s
            if self.active_goal is None and not self.goal_pending_response:
                self.state = SessionState.TERMINATED
                return False, self.state.value
            self.state = SessionState.TERMINATING
            self.active_goal.cancel_reason = self.active_goal.cancel_reason or reason
            if self.active_goal.cancel_requested_t_s is None:
                self.active_goal.cancel_requested_t_s = sim_t_s
            should_cancel = (not self.goal_pending_response) and (not self.cancel_requested)
            if should_cancel:
                self.cancel_requested = True
            return should_cancel, self.state.value
        # Already TERMINATING — repeated stop request is safe and idempotent.
        should_cancel = (
            self.active_goal is not None
            and not self.goal_pending_response
            and not self.cancel_requested
        )
        if should_cancel:
            self.cancel_requested = True
        return should_cancel, self.state.value

    def on_goal_response(self, accepted: bool, sim_t_s: float, action_uuid: str | None = None) -> dict[str, bool]:
        """Process NavigateToPose goal acceptance/rejection, including late callbacks."""
        self.goal_pending_response = False
        rec = self.active_goal
        if rec is None:
            if self.state == SessionState.TERMINATING:
                self.state = SessionState.TERMINATED
            return {'cancel_immediately': False, 'attach_result_cb': False, 'rejected': not accepted}
        if action_uuid:
            rec.action_uuid = action_uuid
        if not accepted:
            rec.status = 'REJECTED'
            rec.result_t_s = sim_t_s
            self.active_goal = None
            self.cancel_requested = False
            if self.state == SessionState.TERMINATING:
                self.state = SessionState.TERMINATED
            return {'cancel_immediately': False, 'attach_result_cb': False, 'rejected': True}
        rec.status = 'ACCEPTED'
        rec.accept_t_s = sim_t_s
        # If session terminated (or goal cancel was requested) while response was in flight:
        cancel_now = (self.state == SessionState.TERMINATING) or self.cancel_requested
        if cancel_now:
            self.cancel_requested = True
            if rec.cancel_requested_t_s is None:
                rec.cancel_requested_t_s = sim_t_s
        return {'cancel_immediately': cancel_now, 'attach_result_cb': True, 'rejected': False}

    def on_goal_result(
        self,
        status_label: str,
        sim_t_s: float,
        remaining_m: float | None = None,
        map_dist_m: float | None = None,
        recoveries: int = 0,
    ) -> GoalLifecycle | None:
        """Process terminal NavigateToPose result. Never restarts a terminated session."""
        rec = self.active_goal
        self.active_goal = None
        self.goal_pending_response = False
        self.cancel_requested = False
        if rec is not None:
            rec.status = status_label
            rec.result_t_s = sim_t_s
            rec.remaining_m = remaining_m
            rec.map_dist_m = map_dist_m
            rec.recoveries = recoveries
        if self.state == SessionState.TERMINATING:
            self.state = SessionState.TERMINATED
        return rec

    def snapshot(self) -> dict[str, Any]:
        return {
            'session_id': self.session_id,
            'seed': self.seed,
            'state': self.state.value,
            'active_wp_id': self.active_goal.wp_id if self.active_goal else None,
            'active_action_uuid': self.active_goal.action_uuid if self.active_goal else None,
            'goal_pending_response': self.goal_pending_response,
            'cancel_requested': self.cancel_requested,
            'total_dispatched': len(self.history),
            'terminate_reason': self.terminate_reason,
            'terminate_t_s': round(self.terminate_t_s, 4) if self.terminate_t_s is not None else None,
        }
