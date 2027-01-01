# Task 65 — Controlled Moving-Simulator Odometry Validation & Measurement Integrity

Reference commit: `68db932d97b5c2d866f484680518cc513ceebc45` · M1: `e907eff` · M2: `6908bec` · Task 64 stall-gate thresholds **frozen** · `J4`/`J5` & manuscript untouched.

## Executive Summary

1. **P1 external review audit (`15/15 CONFIRMED`, `independent_audit.csv`):**
   - `P1.1` (80 prime → 880 B1 gentle): `t63_orig` `44.00 s` suppressed / `0.00000 m` integrated vs `t64_corr` **`1.95 s` suppressed / `19.72145 m` integrated / `0.91455 m` withheld**.
   - `P1.2` (220 saturated prime → 880 B1 gentle): `t64_corr` **`13.95 s` suppressed (`279` steps) / `14.09345 m` integrated / `6.54255 m` withheld** (`(10.0 - 3.0) / 0.5 = 14.0 s`).
   - `P1.3` (880 constant `gamma`-like): both versions give `17.02800 m` input, **`1.16100 m` integrated, `41.00 s` suppressed**, `final_active=1`.
   - `P1.5` (real `FuserNode` re-anchor defect): reproduced live on compiled binary (`diag eff_vx=0.469 while act=True`!) and **fixed in M2 (`6908bec`)**.
   - `P1.7`/`P1.8`: `2555/4708` (`54.27%`) duplicate timestamps in Task 64 P7; `create_wall_timer(20ms)` stamps with `get_clock()->now()` (sim time).
   - `P1.13`: reproduced `verified=True, VERIFIED_REST` on `pose=[20.0, 20.1, 28.0, 28.1]`; **fixed in M1 (`e907eff`)**.
   - `P1.14`: Gamma `loc.log` → `controller.log` (`970` anchors) LOO residual median `0.0206 s`, p95 `0.0611 s`, max `0.2260 s` (zero extrapolation).
   - `P1.15`: source-controlled C++ harness committed at `tools/sim_test_supervisor/task65_stall_gate_harness.cpp`.
2. **P3 real compiled `FuserNode` 12-contract integration test (`test_task65_fuser_integration.py`):** **PASSED** against 3 live `ugv_estimation/fuser_node` processes (`ROS_DOMAIN_ID=99`, deterministic `/clock`), verifying fresh init, normal cruise, active suppression (`twist=0.0`), **re-anchor blackout (`eff_vx=0.0, twist=0.0` after fix!)**, dup/rev/NaN rejection, wheel & IMU clock resets, deactivate/reactivate reset, multi-instance isolation, and disabled-gate pass-through.
3. **P4 filtered-odometry timestamp controls (clean `beta` & `beta+gamma`; 3-robot blocked by zombie `alpha`):**
   - `1bot_beta/beta`: `RTF=0.560`, `rate_wall=52.0 Hz`, **`40.90%` dups** (`319/780`), `pubs=1`, `A=69, C=17, B/D/E/F=0`.
   - `2bot_beta_gamma/beta`: `RTF=0.413`, `rate_wall=51.6 Hz`, **`56.72%` dups** (`439/774`), `pubs=1`, `A=52, C=10, B/D/E/F=0`.
   - `2bot_beta_gamma/gamma`: `RTF=0.413`, `rate_wall=51.6 Hz`, **`56.07%` dups** (`434/774`), `pubs=1`, `A=57, C=5, B/D/E/F=0`.
   - Matches wall-timer prediction `100*(1 - RTF)` (`44.0%` / `58.7%`) with **`pubs=1`**!
4. **P6/P7 controlled moving `M0–M8` benchmark on clean `beta` (`moving_fixture_results.csv`, `stream_completeness.csv`):**
   - **Healthy motion (`M0`, `M1 r1–r3`, `M2 r1–r2`, `M6_reverse`):** **`0` false gate activations**, `terra` & `odom` track GT within `~5–6%`.
   - **Real ridge immobilization w/ `|ω_kin| >= 0.015` (`M4 r1–r3`, `M5`, `M8`):** Gate suppressed **`17.185 m`** of phantom rear-wheel spin while GT moved only **`0.139 m`** (`M8`: suppressed `4.521 / 4.861 m = 93%`!).
   - **Real ridge immobilization w/ `|ω_kin| < 0.015` (`M2 r3`, `M3 r1–r3`):** **`0/116`** gate activations (confirmed observability limit; `+9.1 m` phantom drift passed).
   - **Post-immobilization recovery (`M6_reverse`):** Gate cleared cleanly (`gt=0.894 m, odom=0.839 m, act_n=0/29`).
   - Post-run check: `beta` absent from `dynamic_pose/info`, `/beta/imu pubs = 0`.
5. **P8 historical wheel reanalysis (`historical_wheel_statistics.csv`):**
   - **`J2_baseline/alpha` `fl`** exhibits genuine **signed cancellation**: `mean_signed = -0.0114 rad/s` vs **`mean_abs = 0.1047 rad/s`**, `p95_abs = 0.4497 rad/s`, `pos_int = +2.33 rad`, `neg_int = -2.89 rad` (`50.4%` > `0.05 rad/s`).
   - The other 4 Mode A intervals' front wheels genuinely had small absolute rotation (`abs_int = 0.00–3.89 rad` vs driven rear `bl/br = 77.36–449.38 rad`).
6. **P2 rest verifier & P10 regressions:** All **`9/9`** synthetic rest cases pass (`physical_rest_verification.csv`); revised Task 60 replay distribution unchanged (**`2 PASS / 5 PARTIAL / 2 FAIL`**, fleet `0 PASS / 4 PARTIAL / 2 FAIL`); full 10-suite XML-backed regression matrix recorded in `regression_test_results.json` & `metrics.json`.

## Answers to All 21 Final Questions

| # | Question | Verdict | Evidence |
|---|---|---|---|
| 1 | Was the Task 64 indefinite-latching correction independently reproduced? | **SUPPORTED** | `P1.1`: `t63_orig 44.00 s / 0.00000 m` vs `t64_corr 1.95 s / 19.72145 m` (`task65_stall_gate_harness.cpp`). |
| 2 | What suppression duration remains after a fully accumulated historical stall? | **SUPPORTED** | `P1.2` (`accum=10.0 s`): **`13.95 s`** (`279` steps, `6.54255 m` withheld) = `(10.0 - 3.0) / 0.5`. |
| 3 | Does the corrected gate still suppress sustained Gamma-like disagreement? | **SUPPORTED** | `P1.3`: **`41.00 s` suppressed**, `1.16100 m` integrated out of `17.02800 m` (`final_active=1`). |
| 4 | Does a real FuserNode publish inconsistent pose and twist following a wheel blackout? | **SUPPORTED (fixed in M2)** | Reproduced live before fix (`eff_vx=0.469, act=True`); fixed in `6908bec` (`test_task65_fuser_integration.py` PASSED). |
| 5 | What fraction of filtered odometry timestamps are duplicates? | **SUPPORTED** | Task 64 P7: `54.27%` (`2555/4708`). Task 65 P4: `1bot_beta 40.90%` (`RTF=0.560`), `2bot 56.72% / 56.07%` (`RTF=0.413`). |
| 6 | How many duplicate timestamp groups contain conflicting payloads? | **SUPPORTED** | P4: `C_pose_chg` = **`17`** (`1bot_beta`), **`10`** (`2bot/beta`), **`5`** (`2bot/gamma`); `B/D/E/F = 0` in all 3. |
| 7 | Is the publication timer responsible? | **SUPPORTED** | `create_wall_timer(20ms)` stamped with sim time matches `100*(1 - RTF)` with **`pubs=1`** in every run. |
| 8 | Is the duplication harmful to downstream consumers? | **PARTIALLY SUPPORTED** | `A_identical` groups cause redundant processing only; `C_pose_chg` (`5–17` groups) can deliver updated poses under identical `header.stamp`, affecting timestamp-dedup consumers. |
| 9 | Are simultaneous sensor and estimator recordings verified? | **PARTIALLY SUPPORTED** | Verified for clean `beta` (P6, 6/6 streams) and clean `beta+gamma` (P4). 3-robot live control blocked by zombie `alpha`. |
| 10 | Does the corrected rest verifier reject insufficient jointly supported durations? | **SUPPORTED** | `P1.13` and all `9/9` cases in `physical_rest_verification.csv` pass (`test_task62_integrity.py: 27/27`). |
| 11 | Are all four individual wheel measurements trustworthy during healthy simulated movement? | **SUPPORTED** | During `M1`/`M2 r1–r2`/`M6_reverse`, `terra` & `odom` tracked GT within `~5–6%` with `0` false gate activations. |
| 12 | Are the historical front-wheel signals genuinely stationary or affected by signed cancellation? | **PARTIALLY SUPPORTED** | **`4/5`** Mode A intervals genuinely small (`0.00–3.89 rad`); **`J2_baseline/alpha` `fl`** shows real signed cancellation (`mean_signed=-0.0114` vs `mean_abs=0.1047`, `50.4% > 0.05 rad/s`). |
| 13 | How frequently does the stall gate activate during physically moving control intervals? | **SUPPORTED** | **`0/169`** diag samples during free motion (`M0`, `M1`, `M2 r1–r2`, `M6_reverse`). Active only during real ridge immobilization (`M4`, `M5`, `M7`, `M8`). |
| 14 | How much input displacement is suppressed? | **SUPPORTED** | **`17.808 m`** total across `M0–M8` (`M4 r1–r3: 10.016 m`, `M5: 2.648 m`, `M7: 0.623 m`, `M8: 4.521 m`). |
| 15 | How much physical displacement occurs while suppression is active? | **PARTIALLY SUPPORTED** | On `M4 r1–r3`, `M5`, `M8` (`sup_d=17.185 m`), total GT path was only **`0.139 m`** (true immobilization!). `M7` moved `0.904 m` before hitting the ridge (`sup_d=0.623 m`). |
| 16 | How accurately does terramechanic odometry track the physical simulation reference? | **SUPPORTED** | Free motion: `~4.8–6.1%` under-scale (`M1`: `1.39/1.48 m`, `M2 r1–r2`: `2.52/2.65 m`, `M6`: `0.84/0.89 m`). During rear-wheel slip: over-reports drastically (`M3–M4`: `2.5–3.8 m` vs `0.01–0.07 m` GT). |
| 17 | How accurately does continuous filtered odometry track the simulation reference? | **PARTIALLY SUPPORTED** | Matches `terra` in free motion (`~5–6%`); suppresses `93%` of phantom spin during `|ω_kin| >= 0.015` stalls (`M8: 0.340/4.861 m`); misses straight-line spin (`M2 r3`, `M3`). |
| 18 | How accurately does the map-frame estimate track the reference? | **PARTIALLY SUPPORTED** | Endpoint error stayed `0.17–0.77 m` through `M2 r2`, then grew to `3.997–11.421 m` during the un-gated straight-line wheel-spin immobilization (`M2 r3–M3`). |
| 19 | Are any measured errors attributable to recording artifacts? | **NOT SUPPORTED (for M0–M8)** | Clean `beta` had `0` reversals, `0` pre-spawn IMU pubs, and synchronized sim-time windows; the `M2 r3–M3` error growth is genuine rear-wheel slip. |
| 20 | Which localization limitations remain unidentifiable from existing signals? | **INCONCLUSIVE** | Pure straight-line rear-wheel spin (`|ω_kin| < 0.015`) without independent contact/chassis-motion sensing; `omega_kin` vs `omega_imu` mismatch during commanded turns on slopes. |
| 21 | Is the corrected implementation suitable for a subsequent controlled comparative study? | **PARTIALLY SUPPORTED** | Yes for single/two-robot estimation studies **after** an authorized `thar_desert` restart clears zombie `alpha` and before comparing 3-robot fleets. |

## Artifacts

- Docs: `README.md`, `measurement_contract.md`, `limitations.md`
- CSVs: `independent_audit.csv`, `estimator_transition_results.csv`, `filtered_odom_timestamp_results.csv`, `duplicate_payload_classification.csv`, `historical_wheel_statistics.csv`, `moving_fixture_results.csv`, `stream_completeness.csv`, `physical_rest_verification.csv`
- JSONs: `regression_test_results.json`, `replay_verification.json`, `metrics.json`
- Figures (`10` PNGs): `figures/01_stall_history_vs_suppression.png` through `figures/10_regression_and_rest_summary.png`
