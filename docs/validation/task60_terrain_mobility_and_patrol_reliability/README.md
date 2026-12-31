# Task 60 — Terrain-Aware Local Reachability, Physical Escape Recovery, Actuation Safety & Replay Closure

## Verdict

- **Infrastructure, Actuation Safety & Replay Closure:** **PASS**
  - `789/789` fresh XML-backed regression tests (`ROS_DOMAIN_ID=99`, zero stale XMLs, no duplicate counting)
  - `14/14` deterministic actuation fault matrix (`E1–E14`, `deterministic_test_double`)
  - `38/38` `Replay v19` integrity & deliberate-corruption tests
  - **`9/9`** live Task 60 Gazebo sessions pass strict fresh-process CLI **`Replay v19`** (`errors=[]`, `sensor_archives_ok=1` per robot)
  - `0` `min_phys_err_m > end_phys_err_m` invariant violations (`P0.6` closed)
  - `0` geofence crossings, `0` zero-motion runs, `0` native Gazebo IMU leaks
- **Production-Default Promotion:** **NOT PROMOTED** (`enable_manoeuvre_aware_departure:=false`, `allow_reverse_departure:=false` remain opt-in). Across paired `J1–J3`, `t60_a3` increased dispatches (`54 -> 71`) and `SUCCEEDED` (`35 -> 51`) and achieved `1/9` recovery (`J3_t60_a3/gamma`), but **did not beat `baseline`** on path (`968.05` vs `980.41 m`), coverage (`12,888` vs `14,948 m²`), `SAFE_HOLD` (`876.90` vs `562.27 s`), or arrival precision (`le2|suc = 0.6863` vs `0.9429`).

## Milestone Commits

| Milestone | Scope | Commit |
|---|---|---|
| M1 | P0 audit (`20 CONFIRMED, 2 PARTIALLY CONFIRMED`), Measurement v5, standalone `Replay v19` (`38/38`) | `e31735df` |
| M2 | EMCON fault latching, direct `drive_permitted` gating, direction check, zero re-arm, synchronized preflight & fail-closed startup gate (`14/14` `E1–E14`) | `dff7c3a6` |
| M3 | `J3/beta` failure reconstruction, opt-in manoeuvre-aware curved departure (`P0.18–P0.20` fixes), P7 sensor-supported escape recovery (`90/90` `sblp_planner`) | `16a45fa7` |
| M3.1 | P7 live `min_obs_clearance_m` ranking tie-break fix (live campaign commit) | `86ebdab6` |

## Paired `J1–J3` Whole-Map Fleet Results (6 × 600 s, 18 Robot-Runs)

| Metric | T59 `baseline` | T59 `t59_a3` | **T60 `baseline` (`A0`)** | **T60 `t60_a3` (`A3`)** |
|---|---:|---:|---:|---:|
| Dispatched (`stoch_total`) | 55 | 78 | **54** | **71** |
| `SUCCEEDED` | 35 | 56 | **35** | **51** |
| Accurate `<= 2 m` | 31 | 41 | **33** | **35** |
| Accurate `<= 1 m` | 9 | 15 | **10** | **5** |
| `<= 2 m / Dispatched` | 0.5636 | 0.5256 | **0.6111** | **0.4930** |
| `<= 2 m \| SUCCEEDED` | 0.8857 | 0.7321 | **0.9429** | **0.6863** |
| GT Path Length (m) | 1082.592 | 1224.656 | **980.410** | **968.048** |
| Verified Moving Time (s) | 3046.57 | 3268.27 | **2818.74** | **2650.79** |
| Sensor Coverage (`m²`) | 15,564 | 19,252 | **14,948** | **12,888** |
| `SAFE_HOLD` (s) | 820.65 | 986.55 | **562.27** | **876.90** |
| Recovery (`suc/total`) | 1/5 | 1/14 | **0/4** | **1/9** |
| Geofence Crossings | 0 | 0 | **0** | **0** |
| Zero-Motion Runs | 0 | 0 | **0** | **0** |

## Single-Robot `J3/beta` Diagnostic Controls (180 s, seed `4721`, Excluded From Fleet Totals)

| Session | Variant | GT Path (m) | `<= 2 m` / Dispatched | Recovery | `SAFE_HOLD` | `stop_v5` | `Replay v19` |
|---|---|---:|---:|---:|---:|---:|---:|
| `BETA1_t59_a3` | `t59_a3` (`ma=False`) | 2.861 | 0/3 | 0/2 | 111.79 s | PASS | PASS |
| `BETA2_t60_a2` | `t60_a2` (`ma=True, rev=False`) | 58.970 | 4/5 | 0/0 | 0.00 s | PASS | PASS |
| `BETA3_t60_a3` | `t60_a3` (`ma=True, rev=True`) | 2.869 | 0/3 | 0/2 | 112.52 s | PASS | PASS |

## Key Evidence-Based Answers Summary

- **Independent P0 audit (`independent_audit.md`):** `20 CONFIRMED, 2 PARTIALLY CONFIRMED` — **SUPPORTED**.
- **Actuation hardening (`actuation_safety_contract.md`, `fault_matrix_e1_e14.csv`):** C++ `drive_permitted`, fault latching, direction check, zero re-arm, fail-closed startup gate (`14/14` test doubles; `21/21` clean live startups, `0` restarts) — **SUPPORTED** (live fault injection remains **INCONCLUSIVE** / future work).
- **Manoeuvre-aware curved departure (`manoeuvre_feasibility.md`):** Fixes `P0.18–P0.20` (`90/90` unit tests) — **SUPPORTED** for geometric correctness; **NOT SUPPORTED** as a net fleet performance gain yet.
- **`J3/beta` root cause (`beta_failure_reconstruction.md`):** Benign static DEM (`cost=0.1098`, `dtl=13.5 m`), unmapped live LiDAR obstacle at `(7.61, 1.08)` causing `no_clear_arc` — **SUPPORTED**.
- **Bounded physical recovery (`physical_recovery.md`):** `1/9` `t60_a3` recovery succeeded (`J3_t60_a3/gamma`), `0/4` `baseline`, `J3/beta` remained `0/2` — **PARTIALLY SUPPORTED**.
- **Measurement v5 & standalone `Replay v19` (`measurement_contract.md`):** `38/38` integrity tests, `9/9` live sessions pass strict `v19`, `0` `min > end` violations — **SUPPORTED**.
- **Strict `stop_v5` raw verification:** `3/3` `BETA` + `10/18` fleet runs verified (`4` missing post-stop wheel samples, `4` residual motion) — **PARTIALLY SUPPORTED**.
- **Reserved held-out seeds:** `J4` and `J5` strictly unused — **SUPPORTED**.

## Key Artifacts & Figures

- Docs: `independent_audit.md`, `actuation_safety_contract.md`, `beta_failure_reconstruction.md`, `manoeuvre_feasibility.md`, `physical_recovery.md`, `measurement_contract.md`, `limitations.md`
- Data: `metrics.json`, `experiment_manifest.json`, `regression_test_results.json`, `replay_verification.json`, `replay_v19_task59_audit.json`, `cross_file_consistency.json`, `fault_matrix_e1_e14.csv`, `beta_failure_reconstruction.csv`, `beta_diagnostic_controls.csv`, `mission_productivity.csv`, `fleet_simultaneous_activity.csv`, `physical_arrival_results.csv`, `recovery_results.csv`, `sensor_coverage.csv`, `emcon_actuation_diagnostics.csv`
- Figures: `figures/01_p0_audit_verdicts.png` through `figures/24_regression_matrix_xml.png` (24 PNGs)

## Reproduction Commands

```bash
# Unit & regression checks (ROS_DOMAIN_ID=99)
colcon build --packages-select emcon_hardware_interface sblp_planner
python3 -m pytest -q tools/sim_test_supervisor/test_task60_integrity.py
python3 tools/sim_test_supervisor/test_task60_actuation_fault_matrix.py
python3 -m pytest -q src/2_ugv_fleet_brain/sblp_planner/test/

# Live Gazebo diagnostics & paired J1-J3 campaign (J4/J5 strictly refused)
python3 -u tools/sim_test_supervisor/task60_runner.py --specs "J3:t59_a3:180:beta:BETA1_t59_a3"
python3 -u tools/sim_test_supervisor/task60_runner.py --specs "J3:t60_a2:180:beta:BETA2_t60_a2,J3:t60_a3:180:beta:BETA3_t60_a3"
python3 -u tools/sim_test_supervisor/task60_runner.py --specs "J1:baseline:600,J1:t60_a3:600,J2:t60_a3:600,J2:baseline:600,J3:baseline:600,J3:t60_a3:600"

# Report & 24 figures
python3 tools/sim_test_supervisor/task60_report.py
```
