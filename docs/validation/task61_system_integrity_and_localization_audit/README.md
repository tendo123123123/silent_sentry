# Task 61 — System Measurement Integrity, Physical Stop Verification & GPS-Denied Localization Reliability

Reference commit: `ccd4030ecf0c1fe91ef71158b7c59be03459202b` · Code commit: `a59c942` · Planner/estimator **frozen** · `J4`/`J5` strictly reserved · No manuscript edits.

## Executive Summary

1. **Task 60 replay honesty (`P0.1–P0.3`):** `task60_report.py::_run_fresh_v19()` ran **without** `--require-raw-pose` or `--require-stop-recompute`. Re-running with all strict flags passed **`4/9` sessions (`3/3` `BETA`, `1/6` fleet — only `J1_t60_a3`)**.
2. **Physical stop truth (`P2`):** ALL **8/8** Task 60 `stop_v5` failures were **NOT genuine stopping defects**:
   - `4/8` (`J2_baseline/beta`, `J3_baseline/beta`, `J3_baseline/gamma`, `J3_t60_a3/gamma`) were **normal `< 2 s` braking transients**, settling to `0.000011–0.000170 m` drift and `0.000005–0.044871 rad/s`.
   - `4/8` (`J1_baseline/alpha`, `J2_baseline/alpha`, `J2_t60_a3/beta`, `J2_t60_a3/gamma`) had **`68–364` post-stop wheel samples** settling to `0.000000–0.000033 rad/s`, failing only because `[8, 10 s]` fell inside a teardown pause in `wheel_mag_hist`.
   - **Genuine stopping defects = `0/21`**.
3. **Headline localization discovery (`P3`):** **5 of the 6 high-error runs (`14.87–22.78 m` full RMSE) remained accurate while *moving* (`1.01–1.60 m` RMSE on 4/6!) and diverged massively while *stationary* (`13.80–34.13 m` RMSE!)**, closely tracking `odom_end_err` (`17.96–40.59 m`). All 10 inspected runs had tiny initial error (`0.064–0.315 m`) and **`0` fallback-TF samples in-window**.
4. **Recording & Replay v20 (`P1`, `P4`):** Added immutable recording helpers (`task61_immutable_recording.py` — refuses overwrite, tracks SHA-256, separates acquisition/sorted/dedup) and strict 7-domain verifier `task61_replay_v20.py` (`17/17` tests: positive control, `PARTIAL` on fallback TF, all `14/14` deliberate corruptions rejected). On retained Task 60: **`2` `PASS`, `1` `PARTIAL`, `6` `FAIL`** (never silently unqualified `PASS`).
5. **Whole-system requirements (`P6`):** Out of `14` original requirements (`system_requirements_traceability.csv`): **`4` `SUPPORTED`**, **`8` `PARTIALLY SUPPORTED`**, **`2` `IMPLEMENTED_NOT_VALIDATED`** (communications/RF silence — software state gating only, **zero** physical RF claims).

## P8 — Explicit Answers to All 15 Final Questions

| # | Question | Verdict | Direct Evidence |
|---|---|---|---|
| 1 | Did Task 60's reported replay enforce raw stop recomputation? | **NOT SUPPORTED** | `task60_report.py:44-46,502` passed only `--require-sensor`; omitted `--require-raw-pose` and `--require-stop-recompute`. |
| 2 | How many Task 60 sessions pass complete strict replay? | **PARTIALLY SUPPORTED** | Strict `v19`: **`4/9`** (`3/3` `BETA`, `1/6` fleet `J1_t60_a3`). Strict 7-domain `v20`: **`2/9` `PASS`** (`BETA2`, `BETA3`), `1/9` `PARTIAL` (`BETA1`), `6/9` `FAIL` (fleet). |
| 3 | How many stops were genuinely verified? | **PARTIALLY SUPPORTED** | Raw `stop_v5`: `13/21` (`10/18` fleet). Legacy flag: `21/21`. Post-settle P2 reconstruction: **`21/21` physically stopped** (`0.000002–0.000170 m` post-settle drift). |
| 4 | Which stop failures were measurement failures? | **SUPPORTED** | All `8/8`: `4` teardown recording gaps in `[8,10 s]` (`J1_baseline/alpha`, `J2_baseline/alpha`, `J2_t60_a3/beta`, `J2_t60_a3/gamma`) + `4` `<2 s` braking-transient window artifacts (`J2_baseline/beta`, `J3_baseline/beta`, `J3_baseline/gamma`, `J3_t60_a3/gamma`). |
| 5 | Which stop failures remain physical concerns? | **NOT SUPPORTED** | **`0/21`** genuine physical stopping defects remained after checking post-settle telemetry (`<= 0.0449 rad/s`, `<= 0.00017 m`). |
| 6 | What caused `J1_t60_a3`'s `293.97 s` unknown fleet state? | **SUPPORTED** | Mid-mission absent pose gaps (NOT delayed startup!): `gamma` first=`ws+0.00 s` with single **`293.25 s`** gap, `beta` first=`ws-66.18 s` (`max_gap=109.67 s`), `alpha` first=`ws-235.34 s` (`max_gap=40.44 s`); `0` reversals, `0` duplicates. |
| 7 | Which localization errors remain after timestamp/frame accounting? | **SUPPORTED** | With `100%` exact in-window TF and `0.064–0.315 m` init error, 6 fleet runs still had `7.34–22.78 m` full RMSE (`15.16–39.93 m` max). |
| 8 | What caused the largest observed divergences? | **PARTIALLY SUPPORTED** | In 5/6 diverged runs, error surged **while stationary** (`13.80–34.13 m` RMSE vs `1.01–1.60 m` moving on 4/6) and tracked `odom_end_err` (`17.96–40.59 m`). Exact internal cause (wheel spin vs gyro bias vs TRN stationary gating) requires dedicated ablation (`INCONCLUSIVE` causally). |
| 9 | Is the current localization system consistently reliable? | **NOT SUPPORTED** | While `4/10` control runs stayed `<= 2.0 m` max (`0.71–1.49 m` RMSE), `6/18` fleet runs reached `7.34–22.78 m` RMSE (`26–89%` of samples `> 2 m`). |
| 10 | Does reported navigation success represent physical arrival well? | **PARTIALLY SUPPORTED** | On `baseline`, `94.3%` (`33/35`) of `SUCCEEDED` actions ended `<= 2 m`; on `t60_a3`, only **`68.6%` (`35/51`)**. Outliers like `J3_t60_a3/gamma w002` (`2.94 m`) and `w009` (`10.00 m`) returned `SUCCEEDED` (`map_d=1.99 m`) due to localization error. |
| 11 | Which original Silent Sentry requirements are implemented? | **SUPPORTED** | `14/14` core software modules exist (`REQ-01..REQ-14`), including TRN, SBLP, Nav2/APF, 3-robot namespacing, EMCON software gating, and replay tooling. |
| 12 | Which requirements are experimentally demonstrated? | **PARTIALLY SUPPORTED** | `4/14` `SUPPORTED` in simulation (`REQ-03` sensor integration, `REQ-04` physics sim, `REQ-06` 3-robot isolation, `REQ-07` independent operation); `8/14` `PARTIALLY SUPPORTED`. |
| 13 | Which original requirements remain unverified? | **SUPPORTED** | `REQ-10` (RF link/jamming assumptions) and `REQ-11` (physical RF emission/silence) are `IMPLEMENTED_NOT_VALIDATED`; real-world hardware & cold-start relocalization are unverified. |
| 14 | Smallest remaining set of engineering fixes before a defensible prototype? | **SUPPORTED** | (1) Mitigate stationary/immobilized `odom`/factor-graph drift; (2) keep continuous 4-wheel + pose recording through post-stop settle; (3) prevent observer pose-stream stalls (`J1_t60_a3`); (4) reject/escape unmapped live-LiDAR `no_clear_arc` pockets (`J3/beta`). |
| 15 | What evidence is still missing for a simulation-based systems paper? | **SUPPORTED** | Larger seed count (incl. unsealing `J4`/`J5` only when frozen), stationary-drift causal ablation, full-duration `Replay v20` `PASS` runs with continuous 4-wheel post-stop telemetry, and RF/EMCON link-level simulation if RF claims are kept. |

## Artifacts

- CSVs: `independent_audit.csv`, `recording_integrity.csv`, `stop_verification_results.csv`, `stop_failure_reconstruction.csv`, `mission_window_accounting.csv`, `localization_error_breakdown.csv`, `localization_divergence_events.csv`, `transform_provenance.csv`, `physical_arrival_reconciliation.csv`, `system_requirements_traceability.csv`
- JSONs: `metrics.json`, `replay_verification.json`, `regression_test_results.json`, `p5_live_controls.json`
- Figures (`9` PNGs): `figures/01_physical_stop_timelines.png` through `figures/09_system_requirements_status.png`
- Docs: `README.md`, `limitations.md`
