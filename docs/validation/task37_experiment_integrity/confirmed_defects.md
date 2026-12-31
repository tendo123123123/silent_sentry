# Task 37 Confirmed & Resolved Defects

1. **Orphaned `ros_gz_sim create` processes hijacked 4/9 Task 36 runs (`N2, N5, N6, N7_full_loc`)**:
   - `_spawn_owned()` used `preexec_fn=os.setsid`, and `sp.wait(timeout=...)` raised `TimeoutExpired` without killing the orphaned `ros_gz_sim create` process group.
   - Two orphan creates (`N1` at `(78, 86)` from `task-4314` and `N4` at `(42, -82)` from `task-4321`) waited on `/world/thar_desert/create` and won the spawn race against `N2` (`164.02 m` err), `N5` (`147.08 m` err, 1 despawn/respawn, `590 ms` gap), `N6` (`41.73 m` err), and `N7_full_loc` (`146.74 m` err).
   - Fixed in `task37_live_runner.py` via `_kill_pg()` in `finally`, strict `spawn_rc == 0` + `"Entity creation successful"`, pre/post `gz model --list` absence checks, unique timestamped run dirs (no JSONL append), and `task37_runner_guards.py` (`0.25 m` XY tolerance).
2. **Partial-DEM Free-cell bug in `ObstacleCore::classify_detailed()` / `rasterize_grid()`**:
   - Reproduced exact reviewer counterexample (`conf=1.0, dem_covered=0, supported=1, local_obs=1 -> mask=0, occ=0`).
   - Fixed by adding `evidence_available` tracking active-rule evidence (`dem_covered && dem_offset_available` under `used_dem_only`, else `supported`) and requiring `evid_cnt > 0 && unclass_sup_cnt == 0` for Free (`0`). Legacy obstacle-cloud mask preserved bit-for-bit.
3. **Non-independent Task 36 rasterization check**:
   - Replaced with pure-Python `task37_independent_raster.py` (never calls C++ `rasterize_grid()`) + 3×3 confusion matrix + 5/5 intentional fault injectors.
4. **Task 36 confidence reporting discrepancy**:
   - Corrected: Task 36 `N0` (`0.978644`) and `N7_full_loc` (`0.631039`) actually received `/trn/match_quality`; only the other 7 runs used `startup_default_1.0`.
