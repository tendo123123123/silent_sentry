# Task 60 P7 — Bounded, Sensor-Supported Physical Escape Recovery

## Motivation (from P5)

Reconstruction of `J3/beta` (`beta_failure_reconstruction.md`) showed that
previous recovery attempts failed `0/2` in `T58 J3_t58_a5`, `T59 J3_t59_a3`, and
`T59 J3_baseline` because `_select_recovery_waypoint()` validated recovery
targets only against static costmap/geofence geometry — never against live
local obstacle points along curved departure primitives.

## Implementation (`sblp_goal_generator.py`)

When `enable_manoeuvre_aware_departure:=true` (opt-in; default `false`):

1. **Corridor-retrace verification:** Checks recently traversed corridor
   candidates using `evaluate_departure_primitives()` with live
   `_obs_points_world` and acquisition age, accepting only candidates with at
   least one non-blocked departure primitive (`recovery_corridor_retrace_verified`).
2. **Sensor-verified curved escape:** Ranks all passing primitives from
   `evaluate_departure_primitives()` by `(evidence_status, clearance_m)`
   (`VERIFIED_FEASIBLE > FEASIBLE_WITH_UNCERTAINTY > INSUFFICIENT_EVIDENCE`),
   extending along the exit heading (`1.5, 3.0, 0.0 m`) and excluding previously
   failed recovery targets (`_is_failed_recovery_target`). Emits
   `recovery_sensor_escape` (forward) or `recovery_sensor_escape_rev` (reverse,
   only when `allow_reverse_departure:=true` and sensor-supported).
3. **Preserved safety bounds:** Keeps `max_recovery_attempts=2`,
   `short_escape_arcs:=false`, geofence containment, and fail-closed `SAFE_HOLD`
   when no safe escape exists.

## Unit Verification

- `test_p7_sensor_supported_recovery_selects_clear_reverse_escape`: **PASSED**
  (front arc walled in, rear clear -> selects `recovery_sensor_escape_rev` with
  `wp.x < -1.0`).
- Live physical-escape and patrol-resumption rates are evaluated in Milestone 4.
