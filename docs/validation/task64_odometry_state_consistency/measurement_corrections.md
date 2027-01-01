# Task 64 — Bounded Measurement Corrections (`P1.9`, `P2`)

## 1. `evaluate_physical_rest_strict()` (`tools/sim_test_supervisor/task62_measurement.py`)

Four counterexamples (`CE1–CE4`, `stop_req = 20.0 s`, zero pose & wheel values) all erroneously returned `VERIFIED_REST | CONTINUED_STATIONARITY_VERIFIED | earliest_rest_sim_s = 20.0` before patching:

| Case | Defect | Fix | After Fix |
|---|---|---|---|
| `CE1` (`pose=wheel=[23.0, 23.25, 23.5]`) | Backdated `earliest_rest_sim_s` to `20.0 s` before any supporting sample existed | Use `joint_start_ns = max(stop_req_ns, w_post[0][0], p_post[0][0])`; mark `start_unobserved_gap` when `> max_sample_gap_ns` | `OBSERVED_BRAKING_THEN_REST`, `LATER_TELEMETRY_UNAVAILABLE`, `earliest=23.0` |
| `CE2` (`pose` gap `20.1 → 28.0 s`) | `_check_continued()` ignored pose gaps | Enforce `max_p_gap <= max_sample_gap_ns` and `max_w_gap <= max_sample_gap_ns` in `_check_continued()` | `VERIFIED_REST` (initial), `LATER_TELEMETRY_UNAVAILABLE` (`pose_gap:7.900s`) |
| `CE3` (`pose` ends `20.5 s`, wheels to `30 s`) | `_check_continued()` ignored trailing pose truncation | Require `horizon_end - p_rem[-1][0] <= max_sample_gap_ns` (and same for wheels) | `VERIFIED_REST` (initial), `LATER_TELEMETRY_UNAVAILABLE` (`pose_ends_early:9.500s`) |
| `CE4` (`pose` gap `25 → 29 s`) | `_check_continued()` ignored late interior pose gap | Same contiguous-gap check across entire remaining pose & wheel record | `VERIFIED_REST` (initial), `LATER_TELEMETRY_UNAVAILABLE` (`pose_gap:4.000s`) |
| Positive control (`20.0–30.0 s` @ 4 Hz both) | — | Preserved | `VERIFIED_REST`, `CONTINUED_STATIONARITY_VERIFIED`, `earliest=20.0` |

## 2. Explicit `missing_pose_s` (`P1.9`)

Task 63 `task63_analyze.py` computed `expected_n / avg_rate`, which reconstructed mission duration by construction and hid huge pose gaps (`0.00–0.08 s`). Explicit timestamp-gap summation (`start_gap + end_gap + sum(dt > 0.5 s)`) on the retained Task 60 fleet runs gives:

| Session / Robot | Max Gap (s) | Gaps > 0.5 s | Total Missing Pose (s) | Task 63 Reported (s) |
|---|---:|---:|---:|---:|
| `J1_baseline/gamma` | `7.86` | `1` | **`7.86`** | `0.02` |
| `J1_t60_a3/alpha` | `40.44` | `2` | **`48.50`** | `0.02` |
| `J1_t60_a3/beta` | `109.67` | `4` | **`145.43`** | `0.00` |
| `J1_t60_a3/gamma` | `293.25` | `1` | **`293.25`** | `0.08` |

All other 14 fleet robot-runs had `<= 0.5 s` total missing pose duration.
