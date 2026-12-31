# Task 37 Limitations

1. **`N7_sloped_sand_full_loc` remains `INCONCLUSIVE` for attitude isolation**: Although physically spawned at `(-2.0, 58.0)` cleanly in Task 37 (no longer hijacked to `N4`!), `terramechanic_localization` still initializes `map` at `(0, 0)` (DEM `~7.12 m`) instead of `(-2, 58)` (DEM `~3.85 m`).
2. **Repeated stationary scans are NOT statistically independent samples**: `{tot_complete_groups}` complete acquisition groups come from 8 unique physical viewpoints measured twice (`orderA_fwd`, `orderB_rev`).
3. **Active `tf2::TimePointZero` lookup & stripped `intensity`/`ring`** remain unchanged in `ugv_obstacle_node`.
4. **Single combined Gazebo collision entity** (`terrain_with_vegetation`) prevents semantic contact attribution.
