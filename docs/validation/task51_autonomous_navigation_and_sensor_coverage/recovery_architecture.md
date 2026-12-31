# Task 51 — Recovery Architecture

## Root Cause of Task 50 Recovery Failures
In Task 50, all `11` recovery navigation actions failed (`10 ABORTED`, `1 CANCELED`, `0 SUCCEEDED`). At historical Beta (`A5/C2/D1/F1`) and Gamma (`C2`) failure sites, `AckermannAvoidance::select` always evaluated forward arcs of `length = clamp(dist, 2.0, 6.0 m)` and only a single `-1.5 m` reverse option with full swept footprint padding. Resending distant `8–12 m` recovery goals struck the exact same near-field obstruction.

## Task 51 Production Changes
1. **Short escape forward + multi-distance curved reverse (`enable_short_escape_arcs`):**
   - Evaluates a short `2.0 m` forward escape arc when longer goal-directed arcs are blocked.
   - Evaluates curved reverse arcs at both `reverse_distance` (`1.5 m`) and `0.75 m` so narrow terrain pockets remain escapable without increasing footprint padding risk.
2. **Strict recovery progress verification (`sblp_session.py`, P0.4):**
   - `RECOVERY_SUCCEEDED` strictly requires both a finite non-`None` `local_failure_anchor_xy` AND a finite non-`None` `est_xy` satisfying `hypot(dx, dy) >= recovery_progress_m`. Missing evidence transitions immediately to failure / `SAFE_HOLD`.
3. **Complete geofence containment during recovery (`sblp_goal_generator.py`, P0.8):**
   - Removed the `not is_rec` geofence bypass. Recovery goals are accepted only when their endpoints and swept footprints lie strictly inside the active polygon with margin.
4. **Bounded retries and `SAFE_HOLD`:**
   - Unresolved local traps cap at `max_recovery_attempts = 2`, then enter `SAFE_HOLD` rather than entering unbounded abort loops.
