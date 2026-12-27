# Task 50 Continuous Geofence Enforcement & Dynamic Schema

## Runtime Protection Layers (Estimated Pose Only — Zero Ground Truth)

1. **Candidate Waypoint & Corridor Check (`sblp_core.py`)**: validates full rotated `ALPHA_FULL_COLLISION_BOUNDS` (`[-0.685, 0.700] x [-0.405, 0.405]`), exact straight-segment containment, swept corridor footprint, and DEM/PGM terrain cost threshold (`0.8`).
2. **SBLP Continuous Margin Monitor (`sblp_goal_generator.py`)**: on every tick, computes `footprint_signed_distance()` using live estimated `map -> base_footprint` TF. Cancels active ordinary navigation goals if signed distance drops below `geofence_runtime_margin_m` (`0.25 m`) or `< 0.0 m`.
3. **APF Controller Arc Gate (`apf_controller.cpp`, `ackermann_avoidance.hpp`)**: optional `enable_geofence_protection` (enabled in Task 50 candidate runs) subscribes to `sblp/session_state` to track live `active_polygon` and `polygon_version`. Every candidate forward and reverse arc is transformed from `odom -> map` and rejected if the expanded rotated footprint (`margin = 0.6 m`) exits the polygon. When already inside the margin or outside, only arcs that strictly increase boundary signed distance are permitted.
4. **Checked Curved Reverse (`enable_curved_reverse`)**: allows swept-footprint-checked and geofence-checked reverse arcs at curvatures `{0, ±0.5*max_k, ±max_k}` when all forward arcs are blocked.

## Dynamic Micro-Burst Schema

Production `SBLPCore.apply_micro_burst()` accepts flat coordinate lists under key `polygon` (plus optional `beta`, `l_max`):

```json
{"polygon": [-20.0, -30.0, 45.0, -30.0, 45.0, 35.0, -20.0, 35.0]}
```

Unsupported keys (such as Task 49's `polygon_vertices`), `< 3` vertices, duplicate vertices, zero-area polygons, and self-intersecting polygons are rejected atomically with full state rollback (`H1–H10`).
