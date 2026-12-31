# Task 60 P6 — Manoeuvre-Aware Departure Feasibility

## Defects Fixed (Task 59 `P0.18`–`P0.20`)

All Task 60 manoeuvre-aware checks are gated behind opt-in parameters
(`enable_manoeuvre_aware_departure:=false`, `allow_reverse_departure:=false` by
default), preserving the frozen baseline and `t59_a3` policies unchanged.

1. **Curved-arc swept obstacle sampling (`P0.18`):**
   `evaluate_departure_primitives()` in `terrain_route_evaluator.py` transforms
   live local obstacle points into every sampled pose's body frame along each
   straight, forward Ackermann arc (`R_min` and `1.5*R_min`, `±0.55/±1.05 rad`),
   and optional reverse primitive, checking exact rotated collision bounds
   (`ALPHA_FULL_COLLISION_BOUNDS`) with `0.15 m` inflation margin. A single
   finite obstacle point strictly inside the swept core footprint marks that
   primitive `OBSERVED_BLOCKED`.
2. **Non-evidence never yields `OBSERVED_FREE` (`P0.19`):**
   Unavailable, stale, empty, NaN-only, and direction-irrelevant (e.g.
   behind-robot when moving forward) obstacle clouds explicitly return
   `UNAVAILABLE`, `STALE`, or `NO_RETURNS_OBSERVED` (`INSUFFICIENT_EVIDENCE`).
3. **Endpoint-to-route connectivity (`P0.20`):**
   Every primitive endpoint is checked via `_check_route_connectivity()` against
   the polygon and terrain costmap toward the route target. Disconnected
   endpoints are marked `ROUTE_DISCONNECTED` (`ok=False`).
4. **Explicit feasibility taxonomy:**
   Each primitive emits one of `VERIFIED_FEASIBLE`,
   `FEASIBLE_WITH_UNCERTAINTY`, `INSUFFICIENT_EVIDENCE`, `OBSERVED_BLOCKED`,
   `TERRAIN_BLOCKED`, or `ROUTE_DISCONNECTED`. When no tested primitive passes
   (or `target_arc` is `OBSERVED_BLOCKED` with no `VERIFIED_FEASIBLE` fallback),
   the route returns `eligible=False` and `NO_FEASIBLE_TESTED_DEPARTURE`.

## Unit Verification

`pytest -q src/2_ugv_fleet_brain/sblp_planner/test/` — **`90/90 passed`**.
Key regression tests in `test_task60_manoeuvre_aware.py`:

- `test_p018_curved_obstacle_caught_by_manoeuvre_aware_departure`
- `test_p018_curved_obstacle_blocks_when_no_verified_fallback`
- `test_p019_non_evidence_never_returns_observed_free` (5 parametrized cases)
- `test_p020_endpoint_to_route_connectivity_checked`
- `test_p018_legacy_flag_preserves_frozen_t59_behavior`
