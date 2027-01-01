# Task 64 — Wheel–IMU Stall-Gate State Consistency & Odometry Validation

Reference commit: `a3a31b0d079c5e64e87d0dd2e9955db425f1fa50` · M1: `453e237` · M2: `20df57b` · Final code commit: `2df43ff1f3d07c32375a036e3143f199aa89aa1c` · Zero `J4`/`J5` usage · Zero manuscript edits.

## Executive Summary

1. **P1 independent reproduction (`13/13` confirmed, `independent_audit.csv`):**
   - Compiled the **pinned original** `stall_gate.hpp` (`a3a31b0`): `P1.1 ExpA` (fresh B1 gentle turn) gave **`0/880` suppressed, `20.6360 m` integrated**; `P1.1 ExpB` (same input after 80 stall-priming steps) gave **`880/880` suppressed, `0.0000 m` integrated, `accum = 4.0000 s`** (hysteresis dead zone `0.12 <= 0.2308 < 0.25`); `P1.2` (near-straight `wk=0.002, wi=0.0` after priming) gave **`880/880` suppressed, `0.0000 m` integrated**; `P1.3A/B` cleared in 10 steps (`0.50 s`).
   - Confirmed `fuser_node.cpp` pose/twist mismatch (`P1.6`: continuous pose integrates `eff_vx` while `publish_odometry()` published raw `wheel_state_.last_valid_value`) and `static thread_local WheelImuStallGate` ownership defect (`P1.7`: shared across instances on one thread, split across threads, never reset in `on_activate`/`on_cleanup`/`clock_reset`, and returns `active=1` when disabled).
2. **P1.8 / P3 historical attribution (`historical_attribution.md`):**
   - All **18** retained Task 60 `loc.log` files exist and contain **`44` `stall gate ACTIVE/CLEARED` log lines**, mapped to exact `sim_s` via `679–973` `[EMCON_DIAG]` anchors in each robot's co-recorded `controller.log`.
   - **Mode B (`J3_t60_a3/gamma`): `CONFIRMED` caused by `WheelImuStallGate`.** `loc.log` L634 logs **`ACTIVE` at `505.39 s`** and L697 logs **`CLEARED` at `549.96 s`**, matching the `506.09–550.09 s` `odom_hist` freeze (`0.0000 m`, `1 unique XY` vs GT `14.4325 m`, `terra` `14.7749 m`). All 4 `gamma` moving discrepancies overlap logged `ACTIVE → CLEARED` windows (`mov_1`: `19.22 s`, `mov_2`: `40.34 s`, `mov_3`: `20.20 s`, `mov_4`: `20.50 s`). Honest nuance: `cmd_hist` shows `cmd_w ≈ +0.088 rad/s` during `506–549.5 s`, so `gamma`'s suppression involved ongoing steering `ω_kin` vs `ω_imu` mismatch, not solely the `0.12–0.25` dead zone.
   - **Mode A (`5` stationary high-error intervals):** **`0/5`** exhibit consistent signed 4-wheel motion. All **`5/5`** show **rear-wheel-only spin** (`bl/br = +0.19 to +2.13 rad/s`) with stationary passive front wheels (`fl/fr ≈ 0 rad/s`). In `J3_t60_a3/alpha`, the stall gate **was** active for `166.84 s`, reducing `73.9640 m` of phantom `terra` drift to `18.9109 m`.
3. **P2 bounded measurement corrections (`measurement_corrections.md`, `rest_counterexamples.csv`):**
   - Fixed all `4/4` `evaluate_physical_rest_strict()` counterexamples (`CE1` no longer backdates `23.0 s` to `20.0 s`; `CE2–CE4` return `LATER_TELEMETRY_UNAVAILABLE` across pose gaps/early truncation; positive control remains `CONTINUED_STATIONARITY_VERIFIED`). Added `test_t64_p2_rest_counterexamples_fixed` (`test_task62_integrity.py: 26/26`).
   - Replaced Task 63's broken `missing_pose_s` formula with explicit timestamp-gap summation (`J1_baseline/gamma = 7.86 s`, `J1_t60_a3/alpha = 48.50 s`, `beta = 145.43 s`, `gamma = 293.25 s`).
4. **P4 & P5 production C++ fixes (`20df57b`, `2df43ff`):**
   - `stall_gate.hpp`: added bounded `ambiguous_decay_rate = 0.5` (preserving all existing trigger/clear thresholds), clean reset when `enabled == false`, and diagnostic counters (`suppressed_duration_s`, `suppressed_displacement_m`).
   - `fuser_node.hpp/.cpp`: instance-owned `WheelImuStallGate stall_gate_` under `state_mtx_`, explicit `reset()` on `on_configure`/`on_activate`/`on_cleanup`/`clock_reset`, pose/twist consistency via `last_effective_vx_`, and opt-in `/fuser/stall_gate_diag` (disabled by default, bounded 5 Hz + edges, remapped per robot in `terramechanic_localization.launch.py`).
5. **P6 synthetic comparison (`stall_gate_transition_results.csv`, actual C++ orig vs corr):**
   - `06_stall_then_B1_gentle`: `orig` `sup=45.000 s, int=0.6000 m, final=1` → `corr` **`clear=6.000 s, sup=2.950 s, int=20.3215 m, final=0`**.
   - `07_stall_then_near_straight`: `orig` `sup=45.000 s, int=0.6000 m, final=1` → `corr` **`clear=6.000 s, sup=2.950 s, int=20.3215 m, final=0`**.
   - `15_disable_reenable`: `orig` `clear=-1, final=1` → `corr` **`clear=4.050 s, final=0`**.
   - `05_sustained_disagree` (positive control): **preserved** (`trigger=3.050 s, int=0.6000 m, final=1`).
   - Total pose/twist mismatches across all 18 sequences: **`2,188 → 0`**.
6. **P7 simultaneous 3-robot overlap (`stream_temporal_overlap.csv`):**
   - All **`6/6` streams** (incl. live `/{bot}/fuser/stall_gate_diag` @ 5 Hz) recorded concurrently on all **`3/3` robots** with minimum common source-time overlap **`12.14 s`** (`alpha=13.16 s`, `beta=13.13 s`, `gamma=12.14 s`, `0` reversals). See `limitations.md` §5 for the duplicate-`alpha` cleanup note.
7. **P8 regressions (`regression_test_results.json`, `ROS_DOMAIN_ID=99`, XML-backed at `2df43ff`):**
   - See `metrics.json` and `regression_test_results.json` for the exact fresh XML-backed suite totals (`ugv_estimation 44/44`, `sim_test_supervisor 582/582`, etc.).

## Answers to All 20 Final Questions

| # | Question | Verdict | Direct Evidence |
|---|---|---|---|
| 1 | Was indefinite gate persistence independently reproduced? | **YES** | `P1.1 ExpB` & `P1.2`: `880/880` suppressed, `0.0000 m` integrated, `accum=4.0000 s` on compiled pinned header `a3a31b0`. |
| 2 | Can identical current inputs give different integration results depending on historical gate state? | **YES** | Identical 880 B1 gentle-turn steps give `20.6360 m` fresh (`ExpA`) vs `0.0000 m` after priming (`ExpB`). |
| 3 | Did the existing tests miss that transition sequence? | **YES** | `test_stall_gate.cpp` (7 tests) lacked gentle-turn/near-straight after stall, disable/re-enable, lifecycle reconfig, and multi-instance tests (`P1.4`). |
| 4 | Is the historical Gamma freeze attributable to this mechanism? | **YES (Stall Gate `CONFIRMED`)** | `J3_t60_a3/gamma/loc.log` L634 (`ACTIVE 505.39 s`) → L697 (`CLEARED 549.96 s`) matches `odom_hist` freeze `506.09–550.09 s` (`1 unique XY`, `0.0000 m`). |
| 5 | What evidence explicitly supports or contradicts attribution? | **Supports w/ nuance** | Exact timestamp match across all 4 `gamma` windows (`mov_1..4`) supports `WheelImuStallGate`; `cmd_hist` (`cmd_w≈+0.088 rad/s`) contradicts attributing `506–550 s` *solely* to the `0.12–0.25` dead zone. |
| 6 | Can pose and twist disagree during suppression? | **YES (before fix) / NO (after)** | `fuser_node.cpp` integrated `eff_vx` but published raw `wheel_state_.last_valid_value`. Fixed via `last_effective_vx_` (`twist_mismatch: 2,188 → 0`). |
| 7 | Is stall state isolated across estimator instances? | **NO (before fix) / YES (after)** | Replaced `static thread_local WheelImuStallGate` with mutex-protected instance member `stall_gate_`. |
| 8 | Does lifecycle reconfiguration reset the correct state? | **NO (before fix) / YES (after)** | Added `stall_gate_.reset()` in `on_configure()`, `on_activate()`, and `on_cleanup()`. |
| 9 | Can a clock reset preserve stale suppression evidence? | **YES (before fix) / NO (after)** | Added `stall_gate_.reset()` on `REJECTED_CLOCK_RESET` in both `imu_callback` and `wheel_callback`. |
| 10 | Which Mode A intervals contain consistent signed four-wheel motion? | **NONE (`0/5`)** | All `5/5` show `fl/fr ≈ 0 rad/s` and `bl/br = +0.19 to +2.13 rad/s` (`mixed_sign >> all4_pos`). |
| 11 | Which Mode A intervals remain physically ambiguous? | **All `5/5` (rear-wheel slip)** | Driven rear wheels spin while passive front wheels stay near zero (`historical_mode_a_reconciliation.csv`). `J3_t60_a3/alpha` triggered stall gate for `166.84 s`; other `4/5` had `0.00 s`. |
| 12 | What is the corrected missing-pose duration per historical robot? | **Recomputed explicitly** | `J1_baseline/gamma=7.86 s`, `J1_t60_a3/alpha=48.50 s`, `beta=145.43 s`, `gamma=293.25 s` (other 14 fleet runs `<= 0.5 s`). |
| 13 | Do the four new rest counterexamples receive correct verdicts? | **YES (`4/4` + ctrl)** | `CE1` `earliest=23.0 s` (`OBSERVED_BRAKING_THEN_REST`); `CE2–CE4` `LATER_TELEMETRY_UNAVAILABLE`; positive control `CONTINUED_STATIONARITY_VERIFIED`. |
| 14 | What is the revised historical replay distribution? | **`2 PASS / 5 PARTIAL / 2 FAIL`** | Fleet (`n=6`): **`0 PASS / 4 PARTIAL / 2 FAIL`** (`J1_baseline`, `J1_t60_a3` fail completeness); single-robot (`n=3`): `BETA1=PARTIAL`, `BETA2=PASS`, `BETA3=PASS`. |
| 15 | Did the corrected implementation preserve genuine stall detection? | **YES** | `05_sustained_disagree` identical (`trigger=3.050 s, sup=3.000 s, int=0.6000 m, final=1`); `P41_GenuineSteeringStallTriggersAndSuppressesPairedControl` passes. |
| 16 | Did it eliminate indefinite historical-state suppression in the deterministic counterexamples? | **YES** | Both `06_stall_then_B1_gentle` and `07_stall_then_near_straight` clear at `6.000 s` (`20.3215 m` integrated vs `0.6000 m` before). |
| 17 | Are overlapping sensor and estimator recordings demonstrated? | **YES** | P7 captured all `6/6` streams simultaneously on `alpha` (`13.16 s`), `beta` (`13.13 s`), and `gamma` (`12.14 s`), including `/{bot}/fuser/stall_gate_diag`. |
| 18 | Which localization problems remain unresolved? | **Explicitly bounded** | Straight-line rear-wheel spin (`|ω_kin| < 0.015`) undetectable by yaw-rate gate; commanded-turn `ω_kin` vs `ω_imu` mismatch on sloped/loose terrain; moving-fleet validation of the fix. |
| 19 | Is a subsequent controlled moving-simulator validation justified? | **YES** | To measure the corrected stall gate and twist consistency on moving desert routes (especially a repeat of `J3_t60_a3/gamma` with `/fuser/stall_gate_diag` enabled). |
| 20 | Are J4, J5 and the manuscript preserved? | **YES** | `J4`/`J5` strictly untouched; zero manuscript edits; unrelated `gz.rviz`, `paired_replay.py`, Task 51 JSON, `task57_replay_v16.py` preserved. |

## Artifacts

- Docs: `README.md`, `estimator_state_contract.md`, `historical_attribution.md`, `measurement_corrections.md`, `limitations.md`
- CSVs: `independent_audit.csv`, `stall_gate_transition_results.csv`, `historical_mode_a_reconciliation.csv`, `historical_mode_b_reconciliation.csv`, `stream_temporal_overlap.csv`, `rest_counterexamples.csv`
- JSONs: `regression_test_results.json`, `replay_verification.json`, `metrics.json`
- Figures (`6` PNGs): `figures/01_gate_transitions_orig_vs_corr.png` through `figures/06_overlap_and_regression_summary.png`
