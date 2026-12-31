"""Pure-Python SBLP session, bounded failure recovery & waypoint lifecycle tracker.

Task 50 P3 upgrades:
  - Explicit bounded recovery lifecycle integrated directly into the single session
    state machine (no duplicate competing state machines):
        ACTIVE -> FAILURE_DETECTED -> RECOVERY_PENDING -> RECOVERING
               -> RECOVERY_VERIFICATION -> ACTIVE (on verified progress)
               -> SAFE_HOLD (if recovery exhausted or impossible)
        * -> TERMINATING -> TERMINATED (strictly irreversible)
  - Tracks consecutive aborts, local cluster aborts (within `local_cluster_radius_m`),
    recovery attempts/successes/failures, safe-hold entries, and explicit `goal_kind`
    (`stochastic` vs `recovery`) so recovery actions are never miscounted as ordinary
    stochastic navigation successes.
  - Configurable `enable_failure_recovery=False` preserves historical Task 49 baseline
    behavior strictly for paired baseline-vs-candidate evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SessionState(str, Enum):
    ACTIVE = 'ACTIVE'
    FAILURE_DETECTED = 'FAILURE_DETECTED'
    RECOVERY_PENDING = 'RECOVERY_PENDING'
    RECOVERING = 'RECOVERING'
    RECOVERY_VERIFICATION = 'RECOVERY_VERIFICATION'
    SAFE_HOLD = 'SAFE_HOLD'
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
    goal_kind: str = 'stochastic'  # 'stochastic' | 'recovery'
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
    origin_xy: tuple[float, float] | None = None
    end_xy: tuple[float, float] | None = None

    def to_event(self, session_id: str, seed: int, event_name: str, sim_t_s: float) -> dict[str, Any]:
        return {
            'session_id': session_id,
            'seed': seed,
            'wp_id': self.wp_id,
            'seq': self.seq,
            'action_uuid': self.action_uuid,
            'event': event_name,
            'status': self.status,
            'goal_kind': self.goal_kind,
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

    # Task 50 bounded failure-management configuration
    enable_failure_recovery: bool = True
    max_consecutive_aborts: int = 3
    max_recovery_attempts: int = 2
    local_cluster_radius_m: float = 2.0
    recovery_progress_m: float = 2.0

    # Runtime failure & recovery tracking (production estimated poses only — never GT)
    consecutive_aborts: int = 0
    max_consecutive_aborts_seen: int = 0
    local_cluster_aborts: int = 0
    local_failure_anchor_xy: tuple[float, float] | None = None
    last_failed_goal_xy: tuple[float, float] | None = None
    last_failure_sim_s: float | None = None
    last_failure_reason: str | None = None
    recovery_attempts: int = 0
    total_recovery_attempts: int = 0
    successful_recoveries: int = 0
    failed_recoveries: int = 0
    safe_hold_count: int = 0
    safe_hold_reason: str | None = None
    safe_hold_entered_sim_s: float | None = None
    recovery_transitions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_terminating_or_terminated(self) -> bool:
        return self.state in (SessionState.TERMINATING, SessionState.TERMINATED)

    @property
    def in_safe_hold(self) -> bool:
        return self.state == SessionState.SAFE_HOLD

    def _record_transition(self, event_name: str, sim_t_s: float, detail: str = '') -> None:
        self.recovery_transitions.append({
            'event': event_name,
            'state': self.state.value,
            'sim_t_s': round(float(sim_t_s), 4),
            'consecutive_aborts': self.consecutive_aborts,
            'local_cluster_aborts': self.local_cluster_aborts,
            'recovery_attempts': self.recovery_attempts,
            'detail': detail,
        })

    def can_dispatch(self) -> bool:
        return (
            self.state == SessionState.ACTIVE
            and self.active_goal is None
            and not self.goal_pending_response
        )

    def can_dispatch_recovery(self) -> bool:
        return (
            self.enable_failure_recovery
            and self.state == SessionState.RECOVERY_PENDING
            and self.active_goal is None
            and not self.goal_pending_response
        )

    def request_exhaustion_recovery(
        self,
        reason: str,
        sim_t_s: float,
        *,
        anchor_xy: tuple[float, float] | None = None,
    ) -> bool:
        """Explicit ACTIVE -> FAILURE_DETECTED -> RECOVERY_PENDING transition for candidate exhaustion.

        Task 58 P4 (fixes Task 57 P0.9): stores an explicit finite, timestamped production-estimated
        failure anchor when starting a fresh exhaustion-recovery episode so recovery progress verification
        does NOT fail with `missing_or_nonfinite_progress_evidence`.
        """
        if not self.enable_failure_recovery or not self.can_dispatch():
            return False
        if self.recovery_attempts >= self.max_recovery_attempts:
            return False
        if self.local_failure_anchor_xy is None:
            if anchor_xy is None or not all(math.isfinite(float(v)) for v in anchor_xy):
                return False
            self.local_failure_anchor_xy = (float(anchor_xy[0]), float(anchor_xy[1]))
        self.last_failure_sim_s = sim_t_s
        self.last_failure_reason = reason
        self.state = SessionState.FAILURE_DETECTED
        self._record_transition(
            'FAILURE_DETECTED', sim_t_s,
            f'exhaustion:{reason} anchor=({self.local_failure_anchor_xy[0]:.2f},{self.local_failure_anchor_xy[1]:.2f})',
        )
        self.state = SessionState.RECOVERY_PENDING
        self._record_transition('RECOVERY_PENDING', sim_t_s, f'exhaustion:{reason}')
        return True

    def begin_goal(
        self,
        x: float,
        y: float,
        step_len: float,
        source: str,
        sim_t_s: float,
        *,
        goal_kind: str = 'stochastic',
        origin_xy: tuple[float, float] | None = None,
    ) -> GoalLifecycle | None:
        """Create and mark a new goal as DISPATCHED if session allows it."""
        if goal_kind == 'recovery':
            if not self.can_dispatch_recovery():
                return None
            self.recovery_attempts += 1
            self.total_recovery_attempts += 1
            self.state = SessionState.RECOVERING
            self._record_transition('RECOVERY_STARTED', sim_t_s, f'target=({x:.2f},{y:.2f}) attempt={self.recovery_attempts}')
        elif not self.can_dispatch():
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
            goal_kind=goal_kind,
            dispatch_t_s=sim_t_s,
            status='DISPATCHED',
            origin_xy=origin_xy,
        )
        self.active_goal = rec
        self.goal_pending_response = True
        self.cancel_requested = False
        self.history.append(rec)
        return rec

    def enter_safe_hold(self, reason: str, sim_t_s: float) -> list[str]:
        """Transition into a bounded SAFE_HOLD unless already terminating/terminated."""
        if self.is_terminating_or_terminated or self.state == SessionState.SAFE_HOLD:
            return []
        self.state = SessionState.SAFE_HOLD
        self.safe_hold_reason = reason
        self.safe_hold_entered_sim_s = sim_t_s
        self.safe_hold_count += 1
        self._record_transition('SAFE_HOLD_ENTERED', sim_t_s, reason)
        return ['SAFE_HOLD_ENTERED']

    def request_cancel_goal(self, reason: str, sim_t_s: float) -> bool:
        """Request cancellation of the *single active action* without terminating the session."""
        if self.active_goal is None:
            return False
        if self.cancel_requested:
            return False
        self.cancel_requested = True
        self.active_goal.cancel_requested_t_s = sim_t_s
        self.active_goal.cancel_reason = reason
        return not self.goal_pending_response

    def request_terminate(self, reason: str, sim_t_s: float) -> tuple[bool, str]:
        """Idempotent session termination. Strictly irreversible."""
        if self.state == SessionState.TERMINATED:
            return False, self.state.value
        if self.state != SessionState.TERMINATING:
            self.terminate_reason = reason
            self.terminate_t_s = sim_t_s
            if self.active_goal is None and not self.goal_pending_response:
                self.state = SessionState.TERMINATED
                self._record_transition('TERMINATED', sim_t_s, reason)
                return False, self.state.value
            self.state = SessionState.TERMINATING
            self.active_goal.cancel_reason = self.active_goal.cancel_reason or reason
            if self.active_goal.cancel_requested_t_s is None:
                self.active_goal.cancel_requested_t_s = sim_t_s
            should_cancel = (not self.goal_pending_response) and (not self.cancel_requested)
            if should_cancel:
                self.cancel_requested = True
            return should_cancel, self.state.value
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
            was_recovery = rec.goal_kind == 'recovery'
            self.active_goal = None
            self.cancel_requested = False
            if self.state == SessionState.TERMINATING:
                self.state = SessionState.TERMINATED
            elif was_recovery and self.enable_failure_recovery:
                self.failed_recoveries += 1
                self._record_transition('RECOVERY_FAILED', sim_t_s, 'goal_rejected')
                if self.recovery_attempts >= self.max_recovery_attempts:
                    self.enter_safe_hold('recovery_attempts_exhausted', sim_t_s)
                else:
                    self.state = SessionState.RECOVERY_PENDING
            return {'cancel_immediately': False, 'attach_result_cb': False, 'rejected': True}
        rec.status = 'ACCEPTED'
        rec.accept_t_s = sim_t_s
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
        est_xy: tuple[float, float] | None = None,
        failure_reason: str | None = None,
    ) -> GoalLifecycle | None:
        """Process terminal NavigateToPose result and update bounded recovery lifecycle."""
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
            rec.end_xy = est_xy

        if self.state == SessionState.TERMINATING:
            self.state = SessionState.TERMINATED
            self._record_transition('TERMINATED', sim_t_s, f'goal_finished:{status_label}')
            return rec

        was_recovery = rec is not None and rec.goal_kind == 'recovery'

        if status_label == 'SUCCEEDED':
            # Task 51 P0.4: Recovery success STRICTLY requires finite, non-None
            # failure anchor AND terminal estimated position with verified displacement!
            anchor_ok = (
                self.local_failure_anchor_xy is not None
                and all(math.isfinite(float(v)) for v in self.local_failure_anchor_xy)
            )
            est_ok = (
                est_xy is not None
                and all(math.isfinite(float(v)) for v in est_xy)
            )
            disp_from_anchor = (
                math.hypot(float(est_xy[0]) - float(self.local_failure_anchor_xy[0]),
                           float(est_xy[1]) - float(self.local_failure_anchor_xy[1]))
                if (anchor_ok and est_ok) else None
            )
            if was_recovery and self.enable_failure_recovery:
                if disp_from_anchor is not None and disp_from_anchor >= self.recovery_progress_m:
                    self.state = SessionState.RECOVERY_VERIFICATION
                    self._record_transition('RECOVERY_VERIFICATION', sim_t_s, f'disp={disp_from_anchor:.3f}m')
                    self.successful_recoveries += 1
                    self.consecutive_aborts = 0
                    self.local_cluster_aborts = 0
                    self.local_failure_anchor_xy = None
                    self.recovery_attempts = 0
                    self.state = SessionState.ACTIVE
                    self._record_transition('RECOVERY_SUCCEEDED', sim_t_s, f'disp={disp_from_anchor:.3f}m')
                else:
                    self.failed_recoveries += 1
                    detail = (
                        'missing_or_nonfinite_progress_evidence'
                        if disp_from_anchor is None
                        else f'insufficient_progress:{disp_from_anchor:.2f}m'
                    )
                    self._record_transition('RECOVERY_FAILED', sim_t_s, detail)
                    if self.recovery_attempts >= self.max_recovery_attempts:
                        self.enter_safe_hold(detail, sim_t_s)
                    else:
                        self.state = SessionState.RECOVERY_PENDING
            else:
                self.consecutive_aborts = 0
                if disp_from_anchor is not None and disp_from_anchor >= self.local_cluster_radius_m:
                    self.local_cluster_aborts = 0
                    self.local_failure_anchor_xy = None
                    self.recovery_attempts = 0
                if self.state in (SessionState.FAILURE_DETECTED, SessionState.RECOVERING, SessionState.RECOVERY_VERIFICATION):
                    self.state = SessionState.ACTIVE
            return rec

        if status_label == 'ABORTED':
            self.consecutive_aborts += 1
            self.max_consecutive_aborts_seen = max(self.max_consecutive_aborts_seen, self.consecutive_aborts)
            self.last_failure_sim_s = sim_t_s
            self.last_failure_reason = failure_reason or 'nav2_aborted'
            if rec is not None:
                self.last_failed_goal_xy = (rec.x, rec.y)

            if est_xy is not None:
                if (
                    self.local_failure_anchor_xy is not None
                    and math.hypot(
                        est_xy[0] - self.local_failure_anchor_xy[0],
                        est_xy[1] - self.local_failure_anchor_xy[1],
                    ) <= self.local_cluster_radius_m
                ):
                    self.local_cluster_aborts += 1
                else:
                    self.local_failure_anchor_xy = est_xy
                    self.local_cluster_aborts = 1
            else:
                self.local_cluster_aborts += 1

            if not self.enable_failure_recovery:
                # Baseline Task 49 behavior: leave state ACTIVE for unbounded redispatch.
                return rec

            if was_recovery:
                self.failed_recoveries += 1
                self._record_transition('RECOVERY_FAILED', sim_t_s, f'recovery_aborted:{self.last_failure_reason}')
                if self.recovery_attempts >= self.max_recovery_attempts:
                    self.enter_safe_hold('recovery_attempts_exhausted', sim_t_s)
                else:
                    self.state = SessionState.RECOVERY_PENDING
                return rec

            if (
                self.consecutive_aborts >= self.max_consecutive_aborts
                or self.local_cluster_aborts >= self.max_consecutive_aborts
            ):
                self.state = SessionState.FAILURE_DETECTED
                self._record_transition(
                    'FAILURE_DETECTED',
                    sim_t_s,
                    f'consec={self.consecutive_aborts} cluster={self.local_cluster_aborts} reason={self.last_failure_reason}',
                )
                if self.recovery_attempts >= self.max_recovery_attempts:
                    self.enter_safe_hold('recovery_attempts_exhausted', sim_t_s)
                else:
                    self.state = SessionState.RECOVERY_PENDING
                    self._record_transition('RECOVERY_PENDING', sim_t_s, 'awaiting_checked_recovery_waypoint')
            return rec

        # CANCELED (non-terminating): keep failure counts intact so canceling doesn't erase persistent failures.
        if was_recovery and self.enable_failure_recovery:
            self.failed_recoveries += 1
            self._record_transition('RECOVERY_FAILED', sim_t_s, f'recovery_canceled:{rec.cancel_reason if rec else ""}')
            if self.recovery_attempts >= self.max_recovery_attempts:
                self.enter_safe_hold('recovery_canceled_exhausted', sim_t_s)
            else:
                self.state = SessionState.RECOVERY_PENDING
        return rec

    def recovery_summary(self) -> dict[str, Any]:
        return {
            'enable_failure_recovery': self.enable_failure_recovery,
            'max_consecutive_aborts_cfg': self.max_consecutive_aborts,
            'max_recovery_attempts_cfg': self.max_recovery_attempts,
            'max_consecutive_aborts_seen': self.max_consecutive_aborts_seen,
            'recovery_attempts': self.total_recovery_attempts,
            'successful_recoveries': self.successful_recoveries,
            'failed_recoveries': self.failed_recoveries,
            'safe_hold_entered': self.safe_hold_count > 0,
            'safe_hold_count': self.safe_hold_count,
            'safe_hold_reason': self.safe_hold_reason,
            'safe_hold_entered_sim_s': round(self.safe_hold_entered_sim_s, 4) if self.safe_hold_entered_sim_s is not None else None,
            'stochastic_succeeded': sum(1 for g in self.history if g.goal_kind == 'stochastic' and g.status == 'SUCCEEDED'),
            'recovery_succeeded': sum(1 for g in self.history if g.goal_kind == 'recovery' and g.status == 'SUCCEEDED'),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            'session_id': self.session_id,
            'seed': self.seed,
            'state': self.state.value,
            'active_wp_id': self.active_goal.wp_id if self.active_goal else None,
            'active_action_uuid': self.active_goal.action_uuid if self.active_goal else None,
            'active_goal_kind': self.active_goal.goal_kind if self.active_goal else None,
            'goal_pending_response': self.goal_pending_response,
            'cancel_requested': self.cancel_requested,
            'total_dispatched': len(self.history),
            'consecutive_aborts': self.consecutive_aborts,
            'local_cluster_aborts': self.local_cluster_aborts,
            'recovery_attempts': self.total_recovery_attempts,
            'successful_recoveries': self.successful_recoveries,
            'safe_hold_reason': self.safe_hold_reason,
            'terminate_reason': self.terminate_reason,
            'terminate_t_s': round(self.terminate_t_s, 4) if self.terminate_t_s is not None else None,
        }
