# Task 50 Measurement Contract & Replay v9

## Immutable Recording Snapshot

Before building any trace or summary JSON, `task50_fleet_runner.py` explicitly:
1. Terminates all active SBLP sessions after confirming service discovery.
2. Waits up to `15.0 sim s` for all robots to achieve `verified_stopped` (4 wheels + chassis) and all dispatched actions to reach terminal status.
3. Flushes pending acquisition-time TF lookups using source-sim-time wait semantics (`3.0 sim s`, cap `10.0 wall s`).
4. Stops every `StrictGzPoseObserver` (`obs[b].stop()`) so `*_pose.jsonl` is immutable.
5. Records `recorder_freeze_sim_s` equal to the final written pose source timestamp.

## Explicit Provenance & Denominators

- **TF modes**: `exact` (`|dt| <= 0.05 s`), `interpolated`, `fallback`, `unavailable` — never relabeled.
- **Watchdog evidence**: `OBSERVED_HEALTHY`, `OBSERVED_TRIGGERED`, `NOT_OBSERVED`, `INCOMPLETE` — zero samples never report healthy.
- **Action accounting**: `generated = succeeded + aborted + canceled + rejected + unresolved` (`unresolved = 0` required for completed runs).
- **Coverage provenance**: `physical_footprint_raster` (global `active_cells` exit tracking, unrestricted vs in-region overlap reported separately, `1.00 / 0.50 / 0.25 m` sensitivity) strictly distinguished from `proximity_disk` and `sensor_observed_lidar_returns`.
- **Cross-file consistency**: `check_cross_file_consistency()` computes real set/equality/UUID/path checks without hardcoded literals.
