# Task 60 — Measurement v5 and Standalone Replay v19 Contract

## Fixes Over Task 59 Measurement v4 / Replay v18

| Task 59 Finding | Fix in Task 60 | Module |
|---|---|---|
| `P0.5`: Unclipped scans/actions across `598.99 s` window | `clip_scans_to_window_ns()` and `split_action_windows()` clip strictly to integer-ns `[m_ws_ns, m_we_ns]` | `task60_measurement.py` |
| `P0.6`: `79/152` actions had `min_phys_err_m > end_phys_err_m` | `min_and_end_phys_err_ns()` includes both interpolated endpoints, guaranteeing `min <= end` | `task60_measurement.py` |
| `P0.15`: Missing `[EMCON_DIAG]` defaulted `actual_vel_clamps_total=0` | `classify_counter_value(value, diag_available=...)` emits `None` (`NOT_RECORDED`) when unavailable | `task60_measurement.py`, `task60_runner.py` |
| `P0.16`: `Replay v18` accepted empty baseline + 0-byte NPZ | `validate_npz_sensor_archive()` + strict `Replay v19` checks reject empty/truncated/non-monotonic/bool-masquerade inputs | `task60_replay_v19.py` |
| `P0.17`: Weak synthetic corruption rejection | `test_task60_integrity.py` runs **38/38** checks (3 positive controls + 32 deliberate corruptions + 3 Measurement v5 checks) | `test_task60_integrity.py` |
| Historical out-of-order startup scans in NPZ | `_sort_npz_scans_monotonic()` sorts scans strictly before saving NPZ; `Replay v19` keeps strict monotonicity enforcement enabled | `task60_runner.py`, `task60_replay_v19.py` |
| Stop verification | `verify_physical_stop_from_raw()` evaluates the overlapping post-stop `[stop_req_ns, min(pose_end_ns, wheel_end_ns)]` window | `task60_measurement.py` |

## Strict `Replay v19` Audit of Retained Task 59 Sessions

Saved in `replay_v19_task59_audit.json`:
- **0/6** retained Task 59 sessions pass strict `Replay v19` unchanged due to real historical out-of-order startup scans (`stamps_non_monotonic`) and/or `missing_post_stop_wheel_samples` / `residual_motion_after_stop`.
- All **78/78** Task 59 `t59_a3` TA dispatches (`J1_t59_a3: 29/29`, `J2_t59_a3: 27/27`, `J3_t59_a3: 22/22`) audited cleanly against exact configured TA parameters.
- All **Task 60** live diagnostic runs (`BETA1_t59_a3`, `BETA2_t60_a2`, `BETA3_t60_a3`) passed strict `Replay v19` (`ok=True`, `errors=[]`, `sensor_archives_ok=1`).
