# Task 38 Confirmed & Closed Tooling Defects

1. **Occupancy validator accepted invalid/non-integral values (`42, 255, 0.5`)**: Fixed in `strict_validate_occupancy_array()` with exact population conservation check.
2. **Runner ignored `validate_occupancy_with_metadata()["valid"]` verdict**: Fixed in `task38_moving_campaign.py`; metadata failures (`origin`, `resolution`, `shape`, `frame_id`) now explicitly increment `mode_a_val_failures`/`mode_b_val_failures`.
3. **`_kill_pg()` returned when leader exited with surviving descendant**: Fixed via `/proc` PGID scan in `kill_pg_and_confirm_empty()` (unit-tested with `bash -c 'sleep 30 & exit 0'`).
4. **Failed `gz model --list` returned `[]` confirming absence**: Fixed via `parse_gz_model_list_output()` checking returncode, world name, and `"Available models:"` header.
5. **Retrospective 5th-last settled pose selection**: Replaced with live `check_pose_settled()` recording actual detection timestamp and rejecting stale/timeout.
6. **Production DEM-offset override in Task 37 reference**: Task 38 evaluates BOTH Mode A (production override) and Mode B (fully independent DEM offset).
7. **Unresolved `{tot_complete_groups}` placeholder in Task 37 `limitations.md`**: Confirmed (missing `f` prefix in `task37_report.py`); historical file preserved untouched.
8. **Pinned Task 36 source already called `_stop_owned([sp])` on `TimeoutExpired`**: Confirmed via `git show 7955985`; historical `task-4314` ran pre-edit code, and `task-4321` could still suffer leader/child exit race under `_stop_owned()`.
