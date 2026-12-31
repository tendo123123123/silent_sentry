# Task 51 — Measurement Contract

## Timestamps & Frame Provenance
- Every pose, odometry, LiDAR, TF, wheel, and SBLP event preserves source simulation timestamps (`src_sim_s` / `header.stamp`).
- Acquisition-time TF lookups use a `3.0 sim s` wait window (`10.0 wall s` cap) and record `mode` (`exact` if `|dt| <= 0.05 s`, `interpolated`, `fallback`, or `unavailable`), `signed_dt_s`, and `age_s`.
- All observers (`StrictGzPoseObserver`) are stopped and frozen (`recorder_freeze_sim_s`) *before* summaries, traces, and replays are emitted.

## Watchdog Acknowledgement State Chain
Every watchdog intervention tracks explicit state transitions in both ordinary campaigns and Group E fault tests:

`WATCHDOG_TRIGGERED → CONTAINMENT_REQUESTED → REQUEST_ACKNOWLEDGED / CONTAINMENT_FAILED → ACTION_TERMINATED → PHYSICAL_STOP_VERIFIED`

An unavailable `sblp/terminate_session` service records `CONTAINMENT_FAILED` and keeps `watchdog_enforced = false` rather than fabricating successful containment.

## Arrival Denominators & Active Time
- `total_le_2m`: all actions whose terminal physical error is `<= 2.0 m` (regardless of status).
- `succeeded_le_2m`: strictly `SUCCEEDED` actions whose terminal physical error is `<= 2.0 m`.
- `active_nav_duration_s` and `safe_hold_duration_s` partition each robot's session duration from recorded `sblp/session_state` transitions.
- Pairwise inter-robot SAT clearances are computed at **full resolution** via a two-pointer scan (`full_res_min_pairwise_clearance`, `max_sync_gap <= 0.10 s`).

## Replay Verifier v10 (`task51_replay_verify.py`)
Wraps all v9 checks and adds:
1. Full-resolution two-pointer SAT pairwise clearance check.
2. Rejection of `RECOVERY_SUCCEEDED` lacking valid finite progress evidence.
3. Watchdog acknowledgement check when `watchdog_enforced=true`.
4. Exact arrival denominator check (`succeeded_le_2m`).
5. Fleet active + `SAFE_HOLD` duration balance check.
6. Rejection of fabricated `observed_union_in_region_m2` when sensor recording is unavailable.
