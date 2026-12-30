# Task 57 Terrain Traversability Model

- **Monotonic risk aggregation (`P3`):** Replaced convex blend `0.5 * risk + 0.5 * obs_r` with strictly monotonic noisy-OR `R_total = 1 - (1 - R_terrain) * (1 - R_obstacle)`.
- **Verified P0.8 fixture:**
  - Duplicate returns at `(-8, 0.5)`: `0 -> 0.358392`, `1 -> 0.572262`, `2 -> 0.572262`, `3 -> 0.572262` (strictly monotonic, zero duplicate inflation).
  - Distinct occupied 1 m cells: `0 -> 0.358392`, `1 -> 0.572262`, `2 -> 0.786131`, `3 -> 1.0 (INFEASIBLE)`.
- **Obstacle evidence (`sblp_goal_generator.py::_obs_cb`):** Rejects empty `frame_id`, future stamps (`> +0.05 s`), stale stamps (`> 2.0 s`), uses acquisition-time TF lookup (no latest-TF fallback), full 3D quaternion rotation, treats empty cloud as unavailable (`None`, NOT `OBSERVED_FREE`), and applies order-independent `0.1 m` spatial voxel deduplication.
- **Curvature-continuous departure primitives (`P6`):** Five bounded Ackermann arcs starting from actual candidate terminal orientation `eff_yaw` (`straight`, `±0.55 rad`, `±1.15 rad`), each swept-footprint checked inside the active sector polygon.
- **Traversal memory (`P4`):** Evidence-qualified categories (`VERIFIED_PROGRESS`, `INSUFFICIENT_PROGRESS`, `SUSPECTED_WHEEL_SPIN`, `NO_FEASIBLE_ARC`, `LOCALIZATION_UNCERTAIN`, `CANCELED`, `STALE_SENSOR`, `UNKNOWN_FAILURE`). Nav2 `SUCCEEDED` with `step_len >= 3.0 m` and onboard displacement `< 1.0 m` records `SUSPECTED_WHEEL_SPIN` instead of positive experience; failures record at estimated failure pose.
