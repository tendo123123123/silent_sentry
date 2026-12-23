# Task 41 Limitations

- Configured `initial_map_x/y` represents a one-time startup prior (not continuous GT); `initial_map_z=0.0` keeps the existing map Z band `[-2.0, 4.0]` aligned with the DEM datum-offset estimator.
- Upstream Gazebo Harmonic still leaks silent/unused `NavSat` publisher ads (+1 per removal); `preflight_4state_live()` classifies these honestly as `PASS_WITH_WARNING` while blocking any IMU contamination.
- The combined GLB collision mesh does not expose plant-specific contact names.
- Ground truth remained strictly evaluation-only (and WatchdogV3 safety supervisor).
