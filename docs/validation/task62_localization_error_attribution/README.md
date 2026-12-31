# Task 62 — Localization Error Attribution & Experimental Evidence Integrity

Reference commit: `838bec94a0c8e0b03760706e4b84f93a128bc38b` · Code commit: `eb954d8` · Zero production edits · Zero manuscript edits · `J4`/`J5` strictly reserved.

## Executive Summary

1. **External review reproduction (`P0.1–P0.9`):** `8/9` confirmed, `1/9` **NOT CONFIRMED** (`P0.7` — all **`22,789`** `exact` TF samples across 21 Task 60 robot-runs genuinely had `|returned_sim_s - requested_sim_s| == 0.0000 ms`, `0` in `(0, 50 ms]`, `0` `> 50 ms`, `43` `fallback`).
2. **Replay v21 (`P5`):** Caught **`7/7` counterexamples** (`v20` missed `6/7`!), kept `positive_control = PASS`, and added `19/19` unit/corruption tests (`test_task62_integrity.py`). Across all 9 retained Task 60 sessions: `recording_integrity = 9/9 PASS`, `physical_outcome = 9/9 PASS`, `measurement_completeness = 2 PASS / 5 PARTIAL / 2 FAIL` (overall: `2 PASS / 5 PARTIAL / 2 FAIL`).
3. **Physical rest reconciliation (`P2`):** Using full-trajectory **max excursion + yaw excursion + `>=3` samples + `>=0.5 s` sustained**, all `21/21` Task 60 stops classified as **`13` `VERIFIED_REST` + `8` `OBSERVED_BRAKING_THEN_REST`** (`11 + 7` on fleet `n=18`), with `0` `PERSISTENT_MOTION_OBSERVED`.
4. **Interval-level localization attribution (`P3`):**
   - **5/6 predeclared `high_error` runs** accumulated **`+9.95 m` to `+39.40 m`** inside single observed **stationary intervals with wheels spinning (`1.56–2.89 rad/s`)** (`J2_t60_a3/alpha: +39.40 m`, `J1_baseline/gamma: +22.80 m`, `J3_t60_a3/alpha: +15.92 m`, `J3_baseline/alpha: +13.88 m`, `J2_baseline/alpha: +9.95 m`).
   - **1/6 (`J3_t60_a3/gamma`)** accumulated **`+14.25 m` during `MOVING`** (`stat_d = +0.01 m`).
   - **4/4 predeclared `control` runs** classified `NOMINAL_BOUNDED` (`mov = 0.51–1.04 m`, `stat = 0.50–3.28 m`).
5. **Coordinate frame audit (`P4`):** Task 61's unrotated `odom_end_err_m` / `terra_end_err_m` differed from SE(2) spawn-yaw-rotated errors by up to **`10.150 m`** (`J2_t60_a3/beta`, `spawn_yaw=6.229°`). Global `map`-frame TF vs GT was already frame-consistent (`init_err = 0.064–0.315 m`).
6. **Bounded live recording validation (`P6`):** Verified `dt = 1.190 s` vs `119 × 0.01 s = 1.190 s` exact stats parsing, explicit model presence (`alpha/beta/gamma` present during, absent post via successful `gz model --list`), `18` named pose records, real IMU (`3`) + LiDAR (`2`) deliveries, and `0` native IMU leaks.

## P8 — Explicit Answers to All 15 Final Questions

| # | Question | Verdict | Evidence |
|---|---|---|---|
| 1 | Were all external Replay v20 counterexamples reproduced? | **SUPPORTED** | `6/7` returned `PASS` in `v20` (`CE1–CE5`, `CE7`); `CE6` returned `FAIL`. `v21` catches **`7/7`**. |
| 2 | Did endpoint-only drift conceal intermediate movement? | **SUPPORTED** | Synthetic `1 m` out-and-back excursion gave `post_settle_drift_m=0.0` in Task 61 `_inspect_stop()`. Fixed in `evaluate_physical_rest_strict()` (`max_exc_m=1.0`). |
| 3 | How many historical physical stops are independently verifiable? | **SUPPORTED** | `21/21` on initial contiguous post-stop segment (`13` `VERIFIED_REST`, `8` `OBSERVED_BRAKING_THEN_REST`; fleet `11 + 7`). |
| 4 | Which observations remain inconclusive? | **SUPPORTED** | Post-teardown continuity beyond the contiguous segment (`had_later_wheel_gap=1`), `J1` pose-gap intervals (`J1_baseline`, `J1_t60_a3`), and `cmd_hist` post-`stop_req` callbacks lacking source timestamps. |
| 5 | What produced the impossible Task 61 P5 timestamps? | **SUPPORTED** | Substring bug `"sec:" in ln` matched `"nsec:"`, overwriting `sec` with `660000000`/`840000000` (`delta = 180,000,000 s` instead of `1.18 s`). Fixed via exact regex in `parse_gz_world_stats()`. |
| 6 | Was Task 61 live recording validation sufficient? | **NOT SUPPORTED** | Confirmed `three_robot_spawn_isolation=false`, all 3 presence flags `false`, only `2` pose samples, `1` LiDAR scan, `p5_live_controls_ok=false`. Replaced by verified Task 62 P6. |
| 7 | Did missing data inflate stationary classifications? | **SUPPORTED** | Task 61 `task61_analyze.py:372-377` sent missing neighbor brackets into `errs_stat`. Fixed in `classify_motion_strict()` (returns `UNKNOWN`). |
| 8 | How much error existed before stationary intervals? | **SUPPORTED** | Recorded per-interval in `stationary_interval_analysis.csv` (`err_entry_m`); in the 5 diverged runs, entry error was typically low (`~0.5–3 m`) before ramping during the interval. |
| 9 | How much error accumulated during stationary intervals? | **SUPPORTED** | Max single stationary interval delta: `J2_t60_a3/alpha +39.40 m`, `J1_baseline/gamma +22.80 m`, `J3_t60_a3/alpha +15.92 m`, `J3_baseline/alpha +13.88 m`, `J2_baseline/alpha +9.95 m`. |
| 10 | Which high-error cases primarily diverged while moving? | **SUPPORTED** | **`J3_t60_a3/gamma`** (`mov_pos_accum_m = +14.25 m`, `stat_max_single_iv_delta_m = +0.01 m`). |
| 11 | Were all position comparisons frame-consistent? | **NOT SUPPORTED** | Unrotated `odom_end_err_m`/`terra_end_err_m` in Task 61 differed from SE(2) yaw-rotated errors by up to **`10.150 m`**. `map`-frame TF vs GT comparisons were consistent. |
| 12 | Were exact TF observations genuinely timestamp-matched? | **SUPPORTED** | All **`22,789/22,789`** `exact` samples across 21 Task 60 runs had `|dt| = 0.0000 ms` (`0` in `(0, 50 ms]`, `0` `> 50 ms`). |
| 13 | What causal explanations are supported by the evidence? | **PARTIALLY SUPPORTED** | Strong temporal/kinematic alignment between error ramp, zero GT motion, and spinning wheels (`1.56–2.89 rad/s`) in 5/6 high-error runs; exact internal coupling awaits estimator ablation. |
| 14 | Which explanations remain hypotheses? | **INCONCLUSIVE** | Whether the stationary ramp originates from tire-slip odometry, factor-graph preintegration bias, or TRN gating suppression during immobilization. |
| 15 | Can the measurement infrastructure support a defensible simulation-based research evaluation? | **SUPPORTED** | With immutable recordings (`task61_immutable_recording.py`), zero-hardcoding `task62_report.py`, strict `parse_gz_world_stats()`, `classify_motion_strict()`, full-excursion/yaw `evaluate_physical_rest_strict()`, and `Replay v21` (`7/7` counterexamples caught). |

## Artifacts

- CSVs: `independent_audit.csv`, `replay_counterexamples.csv`, `stop_reconciliation.csv`, `stationary_interval_analysis.csv`, `moving_interval_analysis.csv`, `localization_error_attribution.csv`, `coordinate_frame_audit.csv`, `transform_timestamp_audit.csv`
- JSONs: `live_recording_integrity.json`, `replay_verification.json`, `regression_test_results.json`, `metrics.json`
- Figures (`7` PNGs): `figures/01_moving_vs_stationary_accum.png` through `figures/07_replay_v20_vs_v21_counterexamples.png`
- Docs: `README.md`, `limitations.md`
