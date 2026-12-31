# Task 57 Recovery & Candidate Exhaustion State Machine (`P2`)

Fixes Task 56 `P0.11` (`N3_t56_a6/alpha` repeated 208 `NO_VALID_WAYPOINT` events because `begin_goal(goal_kind='recovery')` rejected recovery while `session.state == ACTIVE` and `_consec_no_wp` was reset before verifying dispatch).

- `SBLPSessionManager.request_exhaustion_recovery(reason, sim_t_s)` performs an explicit bounded transition:
  `ACTIVE -> FAILURE_DETECTED -> RECOVERY_PENDING`
  only when `enable_failure_recovery=True`, `can_dispatch()`, and `recovery_attempts < max_recovery_attempts`.
- `sblp_goal_generator.py::_tick()` emits distinct lifecycle events: `RECOVERY_PROPOSED`, `RECOVERY_DISPATCH_REJECTED`, `RECOVERY_UNAVAILABLE`, `EXHAUSTED_POOL` (to `candidate_log_path`), and `SAFE_HOLD_ENTERED`.
- `_consec_no_wp` is reset **only** when `_send_goal(..., goal_kind='recovery')` returns a non-None `GoalLifecycle`.
- Bounded by both `max_recovery_attempts` (`2`) and elapsed exhaustion sim time (`exhaustion_timeout_s = 60.0 s`), guaranteeing deterministic termination into `SAFE_HOLD`.
