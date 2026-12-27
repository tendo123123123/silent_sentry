# Task 51 — Sensor Coverage Methodology

## Separation of Coverage Concepts
Task 51 explicitly separates:
1. **Physical footprint coverage (`physical_footprint_raster`):** union of vehicle collision footprints swept along Gazebo ground-truth trajectories.
2. **Actual LiDAR-observed surface coverage (`observed_surface_m2`):** grid cells containing valid, finite, acquisition-time-registered LiDAR hit points within `max_range_m = 12.0 m`.
3. **Ray-traced LiDAR free space (`observed_free_space_m2`):** grid cells traversed by Bresenham rays strictly *before* the first valid return along each beam. Cells behind occluding obstacles are **never** marked observed.
4. **Unobserved area (`unobserved_area_m2`):** assigned polygon cells with neither valid surface nor valid ray-traced free-space evidence.

## Compressed Source-Stamped Recording
When `--record-lidar` is enabled, `T51Observer`:
- Subscribes to `/{bot}/scan/points` (`PointCloud2`, sensor frame read dynamically from `header.frame_id`, typically `laser_link`).
- Samples at `1.0 sim Hz`, keeping the nearest valid return per `1°` azimuth bin (`<= 360` points/scan, `0.6 <= r <= 12.0 m`, `-0.95 <= z_sensor <= 2.0 m`).
- Registers each scan using exact acquisition-time `map → sensor_frame` TF queued under the `3.0 sim s` wait window (`10.0 wall s` cap). Scans lacking exact/interpolated TF are marked `valid=false`, `tf_mode=unavailable`, and excluded from observed area.
- Writes compressed `{bot}_lidar_scans.npz` locally under `runs/` (excluded from Git).
- Measures CPU/wall processing time (`proc_wall_s`) and Python peak traced memory (`peak_py_mem_mb`).

## Deterministic Validation Fixtures (V1–V12)
- `V1–V3, V6–V11`: `tools/sim_test_supervisor/test_task51_m2.py`
- `V4, V5, V12`: `tools/sim_test_supervisor/test_task51_h1_h16.py`
