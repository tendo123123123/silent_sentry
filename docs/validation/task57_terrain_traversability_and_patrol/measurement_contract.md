# Task 57 Canonical Measurement Contract (`task57_measurement.py` & `Replay v16`)

1. **Common mission window:** Anchored in integer nanoseconds after expected robots are ready, clipped strictly to the declared source-simulation-time budget (`target_sim_s`). Startup, mission, termination, and teardown are tracked separately.
2. **Interpolation & gaps:** `bracketed_pose_at_ns()` interpolates strictly between surrounding samples with gap `<= 1.0 s`. Gaps `> 1.0 s` return `valid=False, reason=TELEMETRY_GAP`; failed recomputation clears any obsolete `phys_err_m`.
3. **Motion vs stationary vs UNKNOWN:** `extract_motion_and_unknown_intervals()` partitions `[win_start_ns, win_end_ns]` into `MOVING` (`speed >= 0.05 m/s`), `STATIONARY`, and `UNKNOWN` (missing telemetry or jump `>= 5.0 m`).
4. **Conservation invariants:**
   - Fleet movement conservation: `sum(per_robot_moving_s) == 1*mov1 + 2*mov2 + 3*mov3` (residual `< 1e-3 s`).
   - Action status conservation (exact equality `==`, NOT `>`): `stoch_succeeded + stoch_aborted + stoch_canceled + stoch_unresolved == stoch_total`.
5. **Coverage keys:** Reads `task53_measurement.py` producer keys (`per_robot`, `projected_union_in_region_m2`, `projected_pct`, `est_in_region_m2`, `ref_in_region_m2`, `iou`), fixing Task 56's blank `30/30` rows.
6. **Replay v16:** Preserves v8–v15 untouched and adds checks for `draws_used`, contiguous draw IDs, candidate `xy`, finite risk `[0, 1]`, normalized probability vector, `selected_prob` match, `u_sel` inverse-CDF reconstruction of `selected_draw_i`, and `eligible=True` never carrying `cls=INFEASIBLE`.
