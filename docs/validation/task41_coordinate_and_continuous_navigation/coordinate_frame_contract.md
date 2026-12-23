# Global DEM & Non-Origin Spawn Coordinate Frame Contract (Task 41 P0)

## Root Cause Confirmed
Before Task 41 (`b07ebb9`), `SE3FuserCore::initialize_graph()` hardcoded initial translation to `(0, 0, 0)` and `FuserNode` hardcoded initial yaw to `0.0`. Because `synthetic_dem.bin` uses global origin `(-450, -150)` m, every non-origin spawn (`A3, B1–B6, C1`) queried the `(0, 0)` patch of the global DEM instead of `(sx, sy)` (11×11 median-offset-removed residual RMSE up to **`0.6256 m`** at `B4` and **`0.5650 m`** at `A3`, exceeding `tau_prior = 0.30 m`).

## Authoritative Equations
- Local odometry starts at identity: `T_{odom <- base}(0) = I`.
- Configured one-time startup map prior (NOT continuous GT): `T_{map <- base}(0) = (sx, sy, sz, yaw0)`.
- Single authoritative TF split (`localization_frames`):
  `T_{map <- odom} = T_{map <- base} * (T_{odom <- base})^{-1}`
- Composition preserves exact global pose with zero double translation:
  `T_{map <- base} = T_{map <- odom} * T_{odom <- base}`
- Global DEM grid lookup (both `TRNNode` and `ObstacleNode`):
  `col = (x_map - (-450.0)) / 1.0`, `row = (H - 1) - (y_map - (-150.0)) / 1.0`.
- Navigation goals are dispatched directly in global `map` coordinates `(gx, gy)` (no `gx - sx` hack).
- Origin compatibility: default `initial_map_x=initial_map_y=initial_map_z=initial_map_yaw=0.0` reproduces legacy behavior identically.
