# Task 36 Confirmed & Closed Defects

## Closed in Milestone 1 (`097233e`)
1. **Duplicate divergent classifier in `buildAndPublishGrid()`**: Replaced by single-source `ObstacleCore::classify_detailed()` + `ObstacleCore::rasterize_grid()`. All 5 previously zero-grid Task 35 viewpoints (`N0, N1, N2, N4, N5`) now publish occupied cells matching `/scan/obstacles` (`62, 232, 349, 497, 191`).
2. **Unobserved cells coded as FREE (`0`)**: `OccupancyGrid` now strictly emits `-1` (unknown / insufficient support), `0` (supported non-obstacle), and `100` (occupied). Floating-point layers preserve `NaN`.
3. **Hardcoded `traversability = 0.0f`**: Replaced with `NaN` across all `25,600` cells until a validated traversability estimator exists.
4. **Implicit vertical datum offset**: `ClassificationResult` exposes `dem_offset`, `dem_offset_available`, `dem_offset_support`, and `/obstacle/grid` publishes `elevation_prior_aligned` + `support`.
5. **Non-causal `fault_to_verified_stop_s`**: `_compute_stop_timeline()` in `task34_live_runner.py` now separates `fault_to_rest_latency_s`, `fault_to_earliest_verified_latency_s` (`1.5 s` invariant across `2.0 / 4.5 / 7.5 s`), and `fault_to_final_obs_duration_s`.
6. **Confidence provenance & TF diagnostics**: `/obstacle/diagnostics` explicitly publishes `confidence_source`, exact `dem_offset_m`, `in_grid`/`out_of_grid` counts, and read-only `tf_stamp_vs_latest_trans_diff_m`.

## Remaining Open Defects (Deferred — Out of Scope)
1. **`ugv_obstacle_node` uses `tf2::TimePointZero`** (latest TF) instead of `msg->header.stamp` when transforming `/scan/points` (kept unchanged deliberately in Task 36; audited via `/obstacle/diagnostics`).
2. **`/scan/obstacles` strips `intensity` and `ring`** (`point_step: 32 -> 16` bytes).
3. **`IMU` effective rate capped at `100 Hz`** by physics step (`400 Hz` configured in URDF).
4. **No runtime `/obstacle/grid` or `/obstacle/costmap` consumer** in `nav2_trn.launch.py` (`gz.rviz` only for `/obstacle/costmap`).
5. **Single combined Gazebo collision entity** (`terrain_with_vegetation`) prevents semantic contact attribution.
