# Task 35 Confirmed Defects

## P0 Measurement & Parser Defects (FIXED in Milestone 1 `097c147`)
1. **Retrospective stop-verification latency**: Task 34 computed `earliest_verified_t_s = rest_t + 1.0`. Fixed by causal `find_earliest_verified_stop()` in `tools/sim_test_supervisor/task35_metrics.py`; yields identical `1.5 s` across `2.0`, `4.5`, and `7.5 s` windows.
2. **Mixed pre-zero/post-zero displacement**: Task 34 `post_zero_disp_m` spanned `[stop_request_t, end]`. Fixed by `compute_separated_displacements()` returning `stop_req_to_rest_disp_m`, `first_zero_cmd_to_rest_disp_m`, `post_settlement_disp_m`, and `post_verified_stop_disp_m` independently.
3. **Strict `Pose_V` parser gaps**: Hardened `task34_source_pose_parser.py` to reject `sec: junk`, `nsec: junk`, duplicate vector coordinates, multiple inline scalar fields, signed int64 ns overflow, unexpected numeric fields, and missing/invalid entity IDs; added `ts_anomaly` tagging and streaming JSONL persistence.
4. **IEEE-754 float 10 ms dispatch boundary bug**: `1.01 - 1.00 = 0.010000000000000009 > 0.010` misclassified an exact 10 ms dispatch as `after_10ms`. Fixed by `bucket_post_term_dispatches_ns()` using exact integer nanoseconds.
5. **Unpersisted Task 34 raw source poses**: Task 34 saved `0/12` `source_pose_samples.jsonl` files. Fixed in `StrictGzPoseObserver` (`8/8` saved locally in Task 35).
6. **Conflated cancel-response and terminal `CANCELED` timestamps**: Fixed by `extract_cancel_vs_terminal_times()` which never copies `cancel_resp_t_s` into `term_result_t_s`.

## P2–P4 Read-Only Perception & Sensor Defects (DOCUMENTED ONLY — NOT MODIFIED)
1. **Vertical datum mismatch in `ugv_obstacle_node::buildAndPublishGrid()`**: `ObstacleCore::classify()` computes median `dem_offset` (`z_min - dem`, ~`-7 m` at spawn), whereas `buildAndPublishGrid()` omits `dem_offset`. Consequently **5/8** viewpoints (`N0, N1, N2, N4, N5`) published `212–1,549` obstacle points on `/scan/obstacles` while `/obstacle/grid` and `/obstacle/costmap` reported **`0`** lethal cells.
2. **Unobserved cells silently coded as FREE (`0`) in `/obstacle/costmap`**: Across **8/8** viewpoints, `23,346–24,385 / 25,600` (`91.2%–95.3%`) elevation cells were `NaN`, yet `/obstacle/costmap` emitted `unknown_neg1_count = 0` and labeled every unobserved cell free (`0`).
3. **Hardcoded `traversability = 0.0` in `/obstacle/grid`**: All **8/8** viewpoints published `traversability == 0.0` everywhere, including `N7_sloped_sand` (`16.5°` DEM slope, `R = -15.4°`).
4. **Latest-TF lookup (`tf2::TimePointZero`)**: `obstacle_node.cpp` line 114 transforms `/scan/points` using latest TF rather than `msg->header.stamp`, while stamping outputs with `msg->header.stamp`.
5. **Metadata loss on `/scan/obstacles`**: `point_step` drops from `32` to `16` bytes (`intensity` and `ring` stripped).
6. **IMU effective rate capped by physics step**: `bot.urdf.xacro` configures `<update_rate>400</update_rate>`, whereas measured live rate at `N0` is **`100.0 Hz`** (capped by Bullet-Featherstone `step_size: 10 ms` / `100.0 Hz`).
7. **Startup TRN confidence default**: Even with full `terramechanic_localization` running at `N0`, `/trn/match_quality` published `0` messages during the initial ~13 s capture, leaving `obstacle_node` at `confidence_ = 1.0`.
