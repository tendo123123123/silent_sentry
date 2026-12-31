# Task 60 — Honest Limitations and Open Risks

1. **No production-default promotion:** `t60_a3` (`enable_manoeuvre_aware_departure:=true`,
   `allow_reverse_departure:=true`) did **not** outperform `baseline` across
   paired `J1–J3` 3-robot runs on path length (`968.05` vs `980.41 m`), coverage
   (`12,888` vs `14,948 m²`), `SAFE_HOLD` (`876.90` vs `562.27 s`), or arrival
   precision (`le2|suc = 0.6863` vs `0.9429`). All Task 60 flags remain opt-in
   and default `false`.
2. **Persistent `J3/beta` obstacle pocket:** `seed 4721` reproduced the exact
   `(7.61, 1.08)` live-LiDAR `no_clear_arc` trap in `T58`, `T59`, `BETA1`,
   `BETA3`, and `J3_t60_a3/beta`. Only `BETA2_t60_a2` skirted it (`59.0 m`,
   `4/5 <=2 m`), showing the trap is sensitive to centimeters of approach
   geometry rather than reliably solved.
3. **Strict `stop_v5` vs `t51 final_stop_verified`:** While `18/18` fleet
   robot-runs reported `t51 final_stop_verified=True`, raw overlapping-window
   `stop_v5` verified **`10/18`** fleet robot-runs (`3/3` `BETA` controls).
   The remaining `8/18` split into `4` `missing_post_stop_wheel_samples`
   (`J1_baseline/alpha`, `J2_baseline/alpha`, `J2_t60_a3/beta`,
   `J2_t60_a3/gamma`) and `4` `residual_motion_after_stop`
   (`J2_baseline/beta: 0.0512 m / 2.73 rad/s`,
   `J3_baseline/beta: 0.0688 m / 3.12 rad/s`,
   `J3_baseline/gamma: 0.0002 m / 1.51 rad/s`,
   `J3_t60_a3/gamma: 0.0649 m / 3.12 rad/s`).
4. **`J1_t60_a3` unknown pose window & post-window `SAFE_HOLD`:**
   `J1_t60_a3` recorded `UNKNOWN_FLEET_STATE_s = 293.97 s` (`gamma=293.25 s`,
   `beta=145.43 s`, `alpha=48.50 s`) due to delayed pose-recorder startup
   relative to `m_ws`; `beta` and `gamma` entered `SAFE_HOLD` after `m_we`
   (`entries_after_window_end=1`), which `safe_hold_breakdown` separates cleanly.
5. **Test-double vs live fault verification:** Deterministic fault matrix
   `E1–E14` (`14/14`) uses test doubles (`verification_mode=deterministic_test_double`).
   Live Gazebo campaigns observed healthy startup/stop (`E1`), zero restarts
   needed across `21/21` robot startups, and zero runtime EMCON faults; live
   injection of `E2–E14` remains future work.
6. **Reserved seeds & untouched baseline:** `J4` (`4931/5003/5101`) and `J5`
   (`5209/5303/5413`) remain strictly unused. `Task 59 P0.9` internal
   `NodeShared`/NIC mechanism remains unproven beyond process-scoped outbound
   publication failure.
7. **Localization spikes & wheel-speed spike:** Combined RMSE reached
   `23.43 m` (`J2_t60_a3/alpha`), `20.08 m` (`J2_baseline/alpha`), and
   `16.76 m` (`J1_baseline/gamma`). `J3_t60_a3/gamma` recorded a brief peak
   wheel speed around `22.6 rad/s` (consistent with transient wheel spin/bounce).
8. **Small sample size:** Paired `J1–J3` comprises `3` seed groups (`6 × 600 s`,
   `18` robot-runs); sector-level variance (e.g. `J2_t60_a3` strong vs
   `J3_t60_a3` weak) prevents claiming statistical superiority for either policy.
