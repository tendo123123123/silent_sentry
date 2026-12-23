# Task 33 — Confirmed Defects, Corrections & Key Findings

1. **Watchdog polling-sequence defect (`nav_supervisor.py` — CONFIRMED & FIXED in `e9b180f`):**
   - Previously incremented `wd_seq += 1` inside the polling loop regardless of new `/ground_truth/pose` reception, masking cached stationary telemetry (`RUNNING` after 10 s) and misclassifying cached nonzero-command telemetry as `IMMOBILIZED` at `7.0 s` instead of `STALE_TELEMETRY` at `3.0 s`.
   - Fixed by incrementing `self.gt_recv_seq` strictly inside `_gt_cb()` and evaluating `WatchdogV3` on monotonic wall time (`0.20 s` interval) so paused/reversed simulation clocks cannot disable supervision. Verified by `13/13` tests (`test_task33_watchdog.py`) and live Gazebo `B1_obs_interrupt` / `B2_obs_frozen`.

2. **Task 32 reporting defects (`task32_report.py` — CONFIRMED & FIXED in Task 33):**
   - `watchdog_enabled=True` was only active on `A1_stationary`.
   - `stop_verification_results.csv` covered only `4/12` sessions.
   - `post_term_dispatches` was hardcoded `0` for safety fixtures.
   - `cancel_uuid_matched` was inferred from `canceled_count > 0`.
   - `fig31` used hardcoded `yaw=0.0` instead of true historical orientations.
   - `fig29` omitted `Dracaena` trees due to primitive skipping and `map_points[:6000]`.
   - `fig30` used hardcoded triangle counts (`32.71, 14.57, ...`).
   - Natural obstacle scanner source was not committed in Task 32.
   - All fixed cleanly in `task33_glb_audit.py` and `task33_report.py`.

3. **Corrected historical vegetation interaction (3D triangle-vs-OBB SAT analysis):**
   - **`Task13_14_immob` (real `roll=-10.574°, pitch=-2.755°, yaw=-0.365°`):** **`cheiridopsis_succulent` (`xy=0.685 m, xyz=0.686 m`) has `2` actual triangles intersecting Alpha's `base_collision` box (`3d_int=True`).** Direct dynamic drop probe onto `(16.29, 0.86)` confirmed `218` real Bullet contact blocks.
   - **`Task31_B1_end` (`yaw=+92.22°`) & `Task31_C1_end` (`yaw=+88.16°`):** Task 32's 2D XY proximity (`0.134 m` / `0.223 m`) overstated collision risk! True 3D `yacca_leaf_01` vertices sit at **`rel_z ∈ [+0.420, +4.985] m` (above Alpha's `+0.3825 m` chassis roof!)**, yielding **`0` SAT intersecting triangles at level attitude and `0/25` vertex hits across a `±15°` roll/pitch sweep**. Because Task 31 omitted roll/pitch and direct contact streams, B1/C1 vegetation contact is honestly classified **`INCONCLUSIVE`**.

4. **Single baked-world collision entity ambiguity (PROVEN LIVE):**
   - Both `positive_sand_drop` (`261` contact blocks) and `natural_succulent_drop` (`218` contact blocks) report the **identical** Gazebo collision entity: `terrain_with_vegetation::terrain_with_vegetation_link::terrain_with_vegetation_collision`.
   - Negative hover control (`2 m` above sand) reported **`0` contact blocks** (`0` bytes), proving recorder specificity.
