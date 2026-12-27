# Task 47 — Silent Sentry Three-Robot Endurance and Fault Recovery

- **Baseline commit:** `127fe9e81b7a0fe4260feb158d80d125c66f210c` (Task 46 M2)
- **Milestone 1 commit:** `e8467354e4bd4445c5d297f86976d3c396d0f59b` (`task47_motion.py`, `task47_replay_verify.py` v6, `test_task47_integrity.py`, `task46_reconciliation.csv`)
- **Scope:** Max **3 robots** (`alpha`, `beta`, `gamma`) in disjoint regions of the persistent headless Gazebo Harmonic `thar_desert` world.
- **Frozen runtime profile:** `localization_profile:=task24`, `zero_delta_debounce_s:=0.10` explicit on all robots (production default unchanged at `0.0`), `use_sim_time:=true`, `launch_rviz:=false`, `launch_visualizer:=false`. Estimator tuning, physics, sensors, goal tolerances (2.0 m), APF, and SBLP policies unchanged. Ground truth strictly confined to evaluation and independent safety supervision.

> **Excluded from Git:** Raw run logs under `runs/` are retained locally only. Their sizes and SHA-256 prefixes are recorded in [`raw_run_checksums.csv`](raw_run_checksums.csv).

## 1. Task 46 Reconciliation (from `T46_all_20261227T080553Z`)

See [`task46_reconciliation.csv`](task46_reconciliation.csv) (exact integer-ns reconstruction without mutating Task 46 archives):

| Stage | Old cmd overlap (s) | Physical overlap `≥ 0.03 / 0.05 / 0.10 m/s` (common action) | Physical overlap `≥ 0.03 / 0.05 / 0.10 m/s` (full stage) | Min polygon clearance (`BG`, `0.05 m/s`) |
| --- | ---: | ---: | ---: | ---: |
| `M7_all_three_simultaneous_1` | 8.74 | `8.6 / 8.5 / 8.5` | `8.9 / 8.8 / 8.7` | `29.3977 m` (common) / `29.3897 m` (full) |
| `M8_all_three_simultaneous_2` | 7.64 | `7.4 / 7.3 / 7.3` | `7.8 / 7.6 / 7.6` | `30.2142 m` (common) / `30.2142 m` (full) |

- Excluded duration `= 0.0 s` for both stages.
- Entity IDs segmented cleanly (`alpha=[3330, 3498]`, `beta=[3372]`, `gamma=[3414, 3456]`).
- Gamma `bad_imu=1` was cumulative from `M3` onward; source stamp was absent from the Task 46 schema.

## 2. Controlled 60 s Sustained RTF Benchmark (`T47_all_20261227T085621Z`)

Zero competing workloads; 60 s wall-clock steady-state windows after discovery settled (see [`resource_benchmark_60s.csv`](resource_benchmark_60s.csv), [`fig01`](figures/fig01_controlled_rtf_scaling.png), [`fig02`](figures/fig02_cpu_memory_breakdown.png)):

| Robots | Wall (s) | Sim (s) | Achieved RTF | Median 10 s RTF | Min 10 s RTF | Robot CPU % | Gz CPU % | Robot RSS (MiB) | Gz RSS (MiB) | IMU Hz (sim) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0_robots_idle` | 60.05 | 60.05 | **1.0000** | 1.0000 | 1.0000 | 0.0 | 55.2 | 0.0 | 26,326.2 | — |
| `1_robot_alpha` | 60.01 | 60.01 | **1.0000** | 0.9999 | 0.9999 | 197.4 | 59.9 | 1,057.9 | 26,341.0 | `α: 99.95` |
| `2_robots_ab` | 60.02 | 57.10 | **0.9514** | 0.9503 | 0.9396 | 409.8 | 66.6 | 2,234.7 | 26,355.9 | `α: 99.77, β: 92.92` |
| `3_robots_all` | 60.04 | 38.50 | **0.6413** | 0.6424 | 0.6359 | 557.8 | 72.4 | 3,577.3 | 26,370.7 | `α: 99.64, β: 86.88, γ: 88.55` |

- Task 46's `0.14023` reading was a 10-iteration startup transient during DDS/stack discovery; steady-state 3-robot RTF is **`0.6413`** (**4.6× higher**) on this 80-core host (`67.16 GiB` total system RAM used at 3 robots).

## 3. Fault Containment Proof — `M12_gamma` (`T47_all_20261227T085621Z`)

See [`fault_backlog_events.csv`](fault_backlog_events.csv) and [`fig06`](figures/fig06_m12_backlog_proof.png):

- `kill_src_ns = 65774160000000`
- `post_kill_callbacks = 88`
- **`backlog_old_stamps (stamp ≤ kill) = 0`**
- **`new_post_kill_stamps (stamp > kill) = 88`**
- `final_stale_verdict = True`
- **`pass = False`** (preserved honestly: `parameter_bridge` kept forwarding 88 new Gazebo IMU timestamps during `SIGINT` shutdown before exiting, after which stale detection succeeded).

## 4. Attempt Ledger & 3-Robot Endurance Campaign

See [`attempt_ledger.csv`](attempt_ledger.csv) — **both attempts are preserved honestly**:

| Run ID | Mode | Nav pass | Replay v6 | Notes |
| --- | --- | :---: | :---: | --- |
| `T47_all_20261227T085621Z` | `all` | 3 / 6 | `False` (27 errors) | 60 s RTF benchmark + `M12_gamma` proof + endurance Attempt 1 (`max_sim_s=45.0` without cancel-on-timeout left `E1_L3`/`E2_L1`/`E2_L2` `ACTIVE`; caught cleanly by v6). |
| `T47_endurance_20261227T090924Z` | `endurance` | 4 / 6 | **`True` (0 errors)** | Endurance Attempt 2 (`max_sim_s=120.0` + explicit `cancel_goal_async()` and wait). **18/18** causal stops verified, **0** orphaned `ACTIVE`, **0** region crossings. |

### Attempt 2 Endurance Results (`T47_endurance_20261227T090924Z`)

See [`endurance_action_results.csv`](endurance_action_results.csv), [`physical_overlap_results.csv`](physical_overlap_results.csv), [`stop_timelines.csv`](stop_timelines.csv), [`synchronized_clearances.csv`](synchronized_clearances.csv), [`tf_coverage.csv`](tf_coverage.csv), and figures [`fig03`](figures/fig03_physical_overlap_sensitivity.png), [`fig04`](figures/fig04_polygon_clearances.png), [`fig05`](figures/fig05_endurance_arrivals.png), [`fig07`](figures/fig07_endurance_trajectories.png):

- **Actions (18 total):** `13/18 SUCCEEDED`, `5/18 CANCELED` on 120 s timeout (`E1_L3`: all 3 robots; `E2_L3`: Alpha & Beta; Gamma succeeded on `E2_L3`).
- **Physical arrival accuracy:** `10/18 ≤ 2.0 m` (`1/18 ≤ 1.0 m`: Beta `E2_L2` at `0.6510 m`). Three `SUCCEEDED` actions landed slightly outside 2.0 m physically (`E1_L1` Alpha `2.0296 m`, Beta `2.0650 m`; `E2_L2` Gamma `2.2529 m`).
- **Stopping verification:** **`18/18` (`100%`)** causally verified sustained stops; latency range **`1.10–1.51 s`**.
- **Synchronized 3-robot physical motion overlap (primary `≥ 0.05 m/s`, common action window):** **`243.0 s` total** (`E1_L1=8.1`, `E1_L2=13.3`, `E1_L3=117.4`, `E2_L1=28.1`, `E2_L2=16.6`, `E2_L3=59.5 s`), `excluded_s = 0.0` across all 6 stages. At `≥ 0.10 m/s`, `E1_L3=16.8 s` and `E2_L3=0.0 s` reflect slow in-place/sharp 180° turning on the return leg.
- **Full-footprint convex polygon clearance:** **`≥ 24.2988 m`** across all 18 stage-pair evaluations (worst case: `beta_gamma` during `E2_L3` at `66560.05 s`; `alpha_beta ≥ 27.4809 m`, `alpha_gamma ≥ 56.0770 m`). Zero region crossings.
- **TF coverage (per-stage moving window):** `0` unavailable TF samples across all 18 moving action rows (`exact` ranged `0.0%–15.58%`; `E1_L1`/`E1_L2` had 0 exact / 100% fallback). Full-trace v6 replay recorded `1` unavailable TF sample per robot overall (`alpha: 40/1406/1`, `beta: 40/1400/1`, `gamma: 37/1401/1`).
- **IMU anomaly:** Attempt 1 had `0` abnormal IMU events on all 3 robots. Attempt 2 recorded **1** abnormal IMU spike on Alpha (`sim_s = 66407.55`, `|a| = 60.263 m/s²`, `a = (-24.004, 44.104, 33.32) m/s²` during `E2_L2_all_three`, carried cumulatively into `E2_L3_all_three`); Beta and Gamma had `0`.

## 5. Verification — Replay v6 & 9-Suite Regression

See [`replay_verification.json`](replay_verification.json), [`regression_test_results.json`](regression_test_results.json), and [`fig08`](figures/fig08_regression_and_replay_v6.png):

- **Live Replay v6 (`task47_replay_verify.py`):**
  - Attempt 2 (`T47_endurance_20261227T090924Z`): **`ok: true`, `errors: []`** across all 3 robots (`alpha`: `26,601` poses, `beta`: `27,096`, `gamma`: `27,485`). Distinguishes `replay_ok=true` from `stage_pass=false` on timeout-canceled `E1_L3` and `E2_L3`.
  - Attempt 1 (`T47_all_20261227T085621Z`): properly flagged **`ok: false`** (`27` errors on un-canceled `ACTIVE` goals `E1_L3`/`E2_L1`/`E2_L2`).
- **Synthetic Probe Suite (`test_task47_integrity.py`):** **`14/14` passed**, rejecting **12/12** external probe mutations with exact error tags.
- **9-Suite `ROS_DOMAIN_ID=99` Regression Matrix:** **`471/471` passed, `0` failed, `0` skipped** (`84` GTest: `ugv_estimation=32, ugv_local_dem=14, ugv_obstacle=14, ugv_trn=13, bot_navigation=11`; `387` pytest: `sim_test_supervisor=296, sblp_planner=54, silent_sentry_eval=24, silent_sentry_recorder=13`).

## 6. Post-Despawn Native Gazebo Publishers

- **IMU (clean):** `alpha_imu=0, beta_imu=0, gamma_imu=0` after both Attempt 1 and Attempt 2.
- **NavSat (leaking `+1` per spawn/despawn):** Attempt 1 ended at `alpha=70, beta=13, gamma=4`; Attempt 2 ended at **`alpha=71, beta=14, gamma=5`**. Reported separately from clean ROS process shutdown.

## 7. Separate Conclusions & Open Items

1. **RTF / Compute Headroom:** **Sustained 3-robot operation is feasible** at `0.6413` RTF (`557.8%` robot CPU, `72.4%` gz CPU, `3.58 GiB` robot RSS on 80 cores).
2. **Physical Motion Overlap & Clearances:** **Verified.** `243.0 s` synchronized 3-robot physical overlap (`≥ 0.05 m/s`), `0.0 s` excluded, `≥ 24.30 m` full-footprint clearance, `0` crossings.
3. **Stopping & Timeout Safety:** **Verified.** Attempt 2's cancel-on-timeout yielded `0` orphaned `ACTIVE` goals and `18/18` causally verified stops (`1.10–1.51 s`).
4. **Fault Containment & Recovery:** **Partial / honest failure documented.** `M12_gamma` confirmed `0` stale pre-kill backlog and `final_stale_verdict=True`, but `parameter_bridge` emitted `88` fresh Gazebo stamps during `SIGINT` shutdown (`pass=False`).
5. **Localization / Sensor Consistency:** **Mixed.** `0` missing TF samples during moving windows, `exact` TF rate low (`0.0%–15.58%`), 3 `SUCCEEDED` goals finished slightly past 2.0 m (`2.03–2.25 m`), and 1 transient `|a|=60.263 m/s²` IMU spike occurred on Alpha during `E2_L2`.
6. **Readiness for Longer Independent Navigation:** **Ready for bounded 3-robot disjoint navigation with timeout cancellation**, subject to fixing the open items below.

### Explicitly Omitted, Blocked, or Failed Stages
- **Failed (`pass=False`):** `M12_gamma` SIGINT drain race (`88` new stamps forwarded before bridge exit).
- **Failed (Attempt 1, preserved):** `T47_all_20261227T085621Z` endurance Attempt 1 (`max_sim_s=45.0` without cancel-on-timeout left `E1_L3`/`E2_L1`/`E2_L2` `ACTIVE`).
- **Timed out & cleanly canceled (Attempt 2):** `E1_L3` (all 3 robots) and `E2_L3` (Alpha, Beta) exceeded 120 s sim budget during sharp 180° return turns.
- **Unresolved simulator leak:** Native Gazebo NavSat publishers leak `+1` per spawn/despawn (`71/14/5`).
- **Deferred / not executed in Task 47:** Single-robot SBLP repeat runs (seeds `42, 101, 777`).

## 8. Reproduction Commands

```bash
# Unit & probe integrity suite
pytest -q tools/sim_test_supervisor/test_task47_integrity.py

# Live campaign (requires persistent headless thar_desert world already running)
source /opt/ros/jazzy/setup.bash && source install/setup.bash
python3 tools/sim_test_supervisor/task47_campaign.py --mode endurance

# Regenerate CSVs, metrics, replay verification, and figures from saved runs
python3 tools/sim_test_supervisor/task47_report.py
```
