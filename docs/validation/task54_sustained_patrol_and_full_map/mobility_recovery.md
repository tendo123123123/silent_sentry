# Mobility Recovery & F2 120 s Factorial

- Added 2.5 m exclusion radius (`_is_failed_recovery_target` / `_record_failed_recovery_target`) so recovery attempt #2 never repeats attempt #1, and validated every intermediate pose along proposed `_recent_corridor` slices.
- Measured Task 54 recoveries: attempts=`34`, successes=`0`, failed=`32`, `SAFE_HOLD`=`15`.
- Target diversity: unique=`34`, duplicate=`0`.
- See `recovery_factorial_120s.csv`, `recovery_target_diversity.csv`, and `physical_escape_results.csv`.
