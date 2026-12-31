# Task 36 Limitations

1. **`N7_sloped_sand_full_loc` does not isolate attitude**: `terramechanic_localization` initializes `map` at `(0, 0)` (DEM `~7.12 m`), whereas `N7` sits at `(-2, 58)` (DEM `~3.85 m`). The resulting `dem_offset = -6.63 m` reflects the wrong DEM region, so this run cannot isolate the attitude effect alone.
2. **Startup `/trn/match_quality` silence**: All 9 short stationary captures received `0` `/trn/match_quality` messages, so `confidence_source` stayed `startup_default_1.0`.
3. **Co-located natural categories**: Proximity of multiple GLB categories prevents semantic object claims from geometric overlap alone.
4. **Active `TimePointZero` TF**: Moving-robot dynamic TF skew remains unmitigated inside `ugv_obstacle_node` pending a separate TF-synchronization task.
