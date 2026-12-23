# Task 32 — Confirmed Defects & Root Causes

1. **Stale wheel freshness resurrection (`ugv_estimation/src/fuser_node.cpp` — FIXED in `24586b8`):**
   - `wheel_callback()` previously initialized state from the first wheel sample AND refreshed `last_wheel_time_` inside the `dt > 1.0` branch *before* checking `std::isfinite(vel_var) && vel_var < 1e5`.
   - Exact fixture (`t=2.00 vx=0.5 var=0.01`, `t=2.60/3.02/3.06 var=1e6`) resurrected `0.5 m/s` as fresh at `t=3.02 s`.
   - Fixed with explicit pure-C++ `SensorFreshnessState` separating reception, last-valid timestamp, integration anchor, blackout state, and observed-zero (ZUPT). Verified by `30/30` GTest and `9/9` live compiled `fuser_node` fault-injection tests.

2. **Watchdog v3 absent during Task 31 continuous patrol (FIXED in `09d6d13`):**
   - `run_task31_campaign.sh` and Task 31 `nav_supervisor.py` never imported or invoked `SimulationWatchdogV3`.
   - Consequently `C1_endure5_s42` dispatched `W004` (`0.0658 m` in `181 s`) and `W005` (`0.0616 m` in `220 s`) after `W003` stalled (`251 s`).
   - Added `--enable-watchdog` integration in `nav_supervisor.py` calling `/sblp/terminate_session` on unsafe conditions.

3. **D6 already-reached centroid re-dispatch loop (`sblp_core.py` — FIXED in `09d6d13`):**
   - Inside `[-2, 2]^2`, starting at `(0.52, 0)` with `waypoint_tolerance = 2.0 m`, centroid recovery repeatedly emitted `(0, 0)` at `0.52 m < 2.0 m`, causing `6` dispatches in Task 31 D6.
   - Fixed by requiring `rec_step > self.cfg.waypoint_tolerance`, holding safely via `NoValidWaypoint`.

4. **Geofence update missing-TF & center-only check (`sblp_goal_generator.py` — FIXED in `09d6d13`):**
   - Micro-burst updates now latch `_geofence_hold_reason` if TF is missing/stale or if the rotated URDF footprint extends outside the polygon, and cancel active/pending goals.

5. **Corner-only obstacle clearance check (`task31_report.py::_min_obs_surface_clearance` — FIXED in `task32_geometry.py`):**
   - Obstacle `(0.68, 0)` `0.10×0.10` vs Alpha footprint `[-0.685, 0.685] × [-0.405, 0.405]` at `(0, 0, 0)` overlapped, yet corner-only reported `+0.355 m`.
   - Replaced with exact complete polygon-polygon intersection & minimum Euclidean distance (`0.0 m`, `intersects=True`).

6. **Non-interpolating SE(2) RPE (`task31_metrics.py::compute_exact_se2_rpe` — FIXED in `24586b8`):**
   - Previously picked the first sample `>= t_i + delta_s` (returning `5.2 m` on `0.0, 4.9, 5.2 s`).
   - Fixed to linearly interpolate both GT and map poses (wrapped yaw) to exact `t_i + delta_s` (`5.0 m`).

7. **Hardcoded `seed=0` in Task 31 `waypoint_lifecycle.csv` (CONFIRMED & RECOVERED):**
   - All `39/39` rows in Task 31 `waypoint_lifecycle.csv` recorded `seed=0`. Authoritative seeds (`42, 101, 2026, 7, 777, 314, 9001, 1337`) were recovered intact from `sblp_events.jsonl`.

8. **Task 31 `D5_invalid_update` was not stationary (CONFIRMED):**
   - Recorded `2.4776 m` GT 2D path because `w001` was dispatched for `5.2 s` before `/sblp/terminate_session`. Task 32 `D1_invalid_rollback` fixes this with a tiny `[-2, 2]^2` fixture (`0` dispatches).

9. **Natural obstacle collision mismatch (`baked_world/model.sdf` — DISCOVERED, UNCHANGED):**
   - `baked_world/model.sdf` uses the exact same `2.33 GB` `terrain_with_vegetation.glb` (`56,123,490` triangles across `37` materials) for both `<visual>` and `<collision>`.
   - Zero selective vegetation collision removal exists in the actual SDF asset; `Draca_*` (`58.29%`), boulders (`25.96%`), succulents/agave/yucca/cholla (`9.42%`), and bushes (`4.39%`) all carry full collision physics.
   - Streaming GLB inspection found collidable vegetation inside/near Alpha's footprint at **all three historical immobilization locations**: `Task13_14_immob` (`cheiridopsis_succulent` at `0.684 m`), `Task31_B1_end` (`yacca_leaf_01_3Mat` at `0.133 m`, `z=4.59 m`), and `Task31_C1_end` (`yacca_leaf_01_3Mat` at `0.223 m`, `z=4.51 m`).
