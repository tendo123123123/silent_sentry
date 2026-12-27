# Task 48 — Confirmed Defects in Baseline (`b278b97`)

All 17 external review findings were independently verified against committed Task 47 code and retained local raw recordings (`T47_all_20261227T085621Z`, `T47_endurance_20261227T090924Z`). Sixteen are **CONFIRMED**; `P0.17` (Alpha `60.263 m/s²` IMU spike) is **INCONCLUSIVE** due to absent native Gazebo IMU and contact captures in Task 47.

## Summary of Engineering Defects

1. **Inactive safety watchdog (`P0.2`):** `task47_campaign.py` line 376 constructs `SimulationWatchdogV3` inside `tasks[b]["wd"]` but never calls `update()` or constructs `TelemetrySampleV3`.
2. **Ground-truth goal orientation leakage (`P0.3`):** `_run_concurrent_leg` reads `obs[b].samples[-1]` and passes it into `_make_goal`, computing requested Nav2 yaw via `atan2(gy - sy, gx - sx)`.
3. **Incomplete rectangle intersection (`P0.4`):** `task47_motion.py::polygon_clearance_m` checks only vertex containment and vertex-to-edge distance, returning `0.2800 m` for crossed default footprints and `1.5000 m` for crossed `(-2, 2, -0.5, 0.5)` footprints (true value: `0.0 m`).
4. **Pre-window physical-motion leakage (`P0.5`):** `task47_motion.py::compute_physical_overlap_and_clearances` samples velocity at `t_ns - speed_window_ns` without clamping to `window_start_ns`, yielding `0.2 s` overlap during `[1.0 s, 2.0 s]` when all robots stopped at `1.0 s`.
5. **Replay v6 integrity holes (`P0.6`):** All 8 external mutations against `_build_clean_3bot()` passed `verify_live_fleet_run_v6` with `ok=True, errs=[]` (deleted `robots`, deleted action events, altered `moving_together_s`, altered `min_pair_sep_m`, negative `min_pair_clearance_m`, deleted `terminal_result_sim_s`, altered `entity_id`, and raw `RESULT` timestamp shifted to `300.0 s`).
6. **Stale ROS clock & blocking post-leg analysis (`P0.7`):** `task47_campaign.py` ran `evaluate_trajectory_containment` (~5.65 s per robot × 3) plus overlap analysis synchronously without spinning `/clock` between stages. On `E2_L3`, `t_disp = n.sim_now_s()` recorded stale `66464.05 s`, while real acceptance occurred simultaneously for all three robots at `66500.30 s` (`+36.25 s` gap). Thus `max_sim_s=120.0` expired after only `83.78 s` of accepted execution.
7. **Return-leg creep bottleneck (`P0.1`, `P0.15`):** `apf_controller.cpp` pins `linear_vel` to `creep_speed = 0.08 m/s` whenever `|desired_heading| >= 90°` (`cos <= 0`), even when all swept forward Ackermann arcs are obstacle-free. On the `~148°` Task 47 return leg with `R_min = 3.36 m`, robots crept at `0.08 m/s` (`ω = 0.0238 rad/s`) for ~60–117 s, causing 5/6 timeouts on `L3` (Gamma barely finished `E2_L3` because it started rotated to `+30.7°`).
8. **Fail-open progression & ignored readiness (`P0.11`, `P0.13`):** `wait_for_server()` return values were discarded and subsequent legs/sessions dispatched unconditionally even after failed stages.
9. **Stop-request aliasing (`P0.12`):** `t_stop_req` was assigned directly to `t_res` rather than recording independent stop-command timestamps.
10. **M12 signal-time provenance (`P0.10`):** `kill_src_ns` reused `g.last_imu_src_ns` prior to blocking `cleanup_owned_group`.
11. **Session non-independence (`P0.16`):** `E1` and `E2` ran consecutively on identical entities (`alpha=3708, beta=3750, gamma=3792`).
12. **RTF benchmark conflation (`P0.14`):** Task 47 benchmarked stationary operation only; comparing against Task 46's 10-iteration startup snapshot must not be framed as a speedup.
