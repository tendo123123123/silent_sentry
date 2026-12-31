# Task 49 — Independent Three-Robot SBLP Navigation, Region Coverage & Asynchronous Fleet Operation

- **Baseline commit:** `06635abca205dc32dffc9af3979c4348e7d625df` (Task 48 M3)
- **Milestone 1 commit:** [`c1e0b89e366ba5386d4a8f5cf2ea49b7f09877e2`](https://github.com/tendo123123123/silent_sentry/commit/c1e0b89e366ba5386d4a8f5cf2ea49b7f09877e2) (`sblp_goal_generator` provenance, `task49_coverage.py`, `task49_replay_verify.py` v8, `task49_sblp_fleet_runner.py`, `test_task49_integrity.py` `23/23`)
- **Milestone 2 commit:** [`a868dc3164dd5cea6bad2b54102caa579f409c1a`](https://github.com/tendo123123123/silent_sentry/commit/a868dc3164dd5cea6bad2b54102caa579f409c1a) (production `candidate_xy`/`step_len_m` event parsing)
- **Fleet cap:** Permanently **3 robots** (`alpha`, `beta`, `gamma`) in disjoint predefined regions of `thar_desert`.
- **Frozen runtime baseline:** `localization_profile:=task24`, `zero_delta_debounce_s:=0.10`, `enable_clear_turn_speed:=true`, `l_min=8.0`, `l_max=80.0`, `levy_beta=1.8`, `terrain_cost_threshold=0.8`, `use_terrain_gating:=true`, `2.0 m` goal tolerance. Raw recordings excluded under `runs/` (checksums in [`raw_data_checksums.csv`](raw_data_checksums.csv)).

## 1. Executive Summary

Task 49 transitioned Silent Sentry from scripted translated Nav2 routes (Task 48) to **three genuinely independent, asynchronous production `sblp_planner/sblp_goal_generator` instances** operating across three distinct natural-terrain regions of `thar_desert`:

- **`262` genuine production SBLP waypoints dispatched** across Groups A–E (`α=45`, `β=153`, `γ=64`): **`80 SUCCEEDED`, `160 ABORTED` (real natural terrain/obstacles), `21 CANCELED`, `1` in-flight at E_faults shutdown**.
- **`453` candidate waypoint rejections** logged directly from `SBLPCore`: `center_outside=261`, `terrain_lethal=184`, `terminal_footprint_outside=8`.
- **Physical arrivals:** **`50 ≤ 2.0 m`**, **`8 ≤ 1.0 m`** (strictly separated from Nav2 action status).
- **Extended 3-robot endurance (`D1_ext_7_777_31415`, `600.0 s` sim, `RTF = 0.6633`):** `α=14`, `β=67`, `γ=10` async waypoints; spatial-union coverage **`423.0 m²` (`2.456%`)**, `0.0 m²` inter-robot overlap (`α: 179 m² / 3.182% / 0.802 m²/m`, `β: 59 m² / 0.983% / 0.791 m²/m`, `γ: 185 m² / 3.304% / 0.842 m²/m`).
- **Trajectory diversity (`trajectory_diversity.csv`, `fig17`):** Translation-normalized pairwise RMSD **`13.39–40.93 m`** across all moving multi-robot pairs (`C1`: `34.65 / 35.65 / 27.95 m`).
- **Minimum exact SAT inter-robot clearance:** **`36.5573 m`** (`B1_ab_42_101`, `alpha_beta`) — >3.6× the `10.0 m` assigned region gap.
- **Sustained async SBLP RTF (`fig24`):** `1 robot = 1.000`, `2 robots = 0.984`, **`3 robots = 0.659`** (`C1–C3`: `0.6552–0.6585`; `D1`: `0.6633`).
- **Acquisition-time TF (`P4.1` retrospective resolution, `fig23`):** **Alpha hit `100.0%` exact TF** in all 9 moving sessions (`A1–D1`) and `88.14%` in `E` (all 3 robots hit `88–96%` in `E`). Beta/Gamma lagged to `~1–8%` exact during multi-robot motion (`1.41 s` median `map->odom` lag).
- **9-Suite `ROS_DOMAIN_ID=99` Regression Matrix:** **`527/527` passed** (`85` GTest XML + `442` pytest, `0` failed, `0` skipped; `+23` over Task 48 baseline `504`).
- **Cross-file consistency:** `4/4` checks `TRUE` ([`cross_file_consistency.json`](cross_file_consistency.json)).
- **Replay v8:** `23/23` synthetic tests passed (C1–C6 + all 20 deliberate corruptions + clean async 3-bot control). On live runs, `0/10` passed strictly due to `session_duration_mismatch` (background `pose.jsonl` flushing `14–60 s` during `_stop_robot` after snapshot), plus `D1/gamma` unverified final stop and `E_faults` absent `watchdog_hist` (documented honestly in [`limitations.md`](limitations.md)).

## 2. Campaign Results

| Group / Session | Robots (Seeds) | Sim (s) | RTF | Union Cov (`m²` / `%`) | Min SAT Clr (m) |
| --- | --- | ---: | ---: | ---: | ---: |
| `A1_alpha_s42` | `α (42)` | 191.2 | 1.0000 | `65.0 / 1.156%` | — |
| `A2_alpha_s101` | `α (101)` | 624.0 | 1.0000 | `47.0 / 0.836%` | — |
| `A3_alpha_s777` | `α (777)` | 186.9 | 1.0000 | `65.0 / 1.156%` | — |
| `B1_ab_42_101` | `α (42), β (101)` | 240.0 | 0.9845 | `153.0 / 1.316%` | `36.5573` |
| `B2_ab_2026_777` | `α (2026), β (777)` | 240.0 | 0.9837 | `117.0 / 1.006%` | `86.5181` |
| `C1_42_101_2026` | `α (42), β (101), γ (2026)` | 360.1 | 0.6552 | `315.0 / 1.829%` | `37.1585` |
| `C2_101_2026_42` | `α (101), β (2026), γ (42)` | 360.0 | 0.6585 | `139.0 / 0.807%` | `58.4824` |
| `C3_2026_42_101` | `α (2026), β (42), γ (101)` | 360.1 | 0.6575 | `223.0 / 1.295%` | `49.2590` |
| `D1_ext_7_777_31415` | `α (7), β (777), γ (31415)` | 600.0 | 0.6633 | `423.0 / 2.456%` | `50.6306` |

## 3. Group E Failure Containment (`fault_recovery_results.csv`, `fig21`)

- **`E1` Gamma SBLP terminate:** `gamma_state_terminated=True`, Alpha IMU age `0.000 s`, Beta `0.009 s`.
- **`E2` Beta cancel goal:** `["CANCEL_REQUESTED", "CANCEL_RESPONSE", "CANCELED", "DISPATCHED", "ACCEPTED"]` — clean reselection.
- **`E3` Corrected M12 bridge interruption:** process-group teardown **`0.636 s`** (13.6× faster than Task 48's `8.66 s`), `queued=0`, `during_teardown=0`, `after_exit=16` (in-flight CycloneDDS drain), **`stale_detected=True`** (`3.158 s`), `alpha/beta` remained live.
- **`E4` Gamma clean restore:** `gamma_imu_fresh=True`, `imu_pubs={1,1,1}`, `cmd_pubs={1,1,1}`, `recovery_clean=True`.
- **`E5` Valid geofence update:** `alpha_polygon_version=0` (`isolated_to_alpha=False` — reported honestly).
- **`E6` Invalid geofence rollback:** `rejected_event_seen=True`, `polygon_version_unchanged=True`.

## 4. Answers to All 30 Mandatory Questions

| # | Question | Verdict | Quantitative Answer |
| --- | --- | :---: | --- |
| 1 | Were Task 48 trajectories genuinely generated by SBLP? | **NOT SUPPORTED** | Fixed XY translations (`(30,-10)`, `(60,-20)`); no `sblp_goal_generator`. |
| 2 | Are all three Task 49 robots running independent production SBLP instances? | **SUPPORTED** | Isolated `/alpha`, `/beta`, `/gamma` `sblp_goal_generator` processes. |
| 3 | Did each robot use a distinct verified RNG seed? | **SUPPORTED** | Verified in `sblp_seed_provenance.csv` (`42/101/2026` rotated, `7/777/31415` in `D1`). |
| 4 | Were any primary navigation waypoints hardcoded? | **NOT SUPPORTED** | `0` hardcoded goals; all `262` carry `DISPATCHED` events from `SBLPCore`. |
| 5 | Did robots independently generate subsequent waypoints without waiting for peers? | **SUPPORTED** | Demonstrated across `B1–B2`, `C1–C3`, `D1` (`fig06` staggered Gantt). |
| 6 | How many genuine waypoints did each robot generate? | **SUPPORTED** | `α=45`, `β=153`, `γ=64` (total `262`). |
| 7 | How many proposals were rejected and why? | **SUPPORTED** | `453`: `center_outside=261`, `terrain_lethal=184`, `terminal_footprint_outside=8`. |
| 8 | How many navigation actions succeeded, aborted or were canceled? | **SUPPORTED** | `80` `SUCCEEDED`, `160` `ABORTED`, `21` `CANCELED` (`1` in-flight at `E_faults` exit). |
| 9 | How many physically arrived within `1.0 m` and `2.0 m`? | **SUPPORTED** | `8 ≤ 1.0 m`, `50 ≤ 2.0 m`. |
| 10 | Maximum uninterrupted autonomous operation duration? | **SUPPORTED** | `600.0 s` sim (`D1_ext_7_777_31415`; `A2_alpha_s101`: `624.0 s` single robot). |
| 11 | How different were the three trajectories after translation normalization? | **SUPPORTED** | Pairwise RMSD `13.39–40.93 m` (`C1`: `34.65 / 35.65 / 27.95 m`). |
| 12 | How much unique area did each robot explore? | **SUPPORTED** | `D1`: `α=179 m² (3.182%)`, `β=59 m² (0.983%)`, `γ=185 m² (3.304%)`. |
| 13 | What was the combined fleet coverage? | **SUPPORTED** | `D1`: `423.0 m²` (`2.456%` spatial union, `0.0 m²` overlap). |
| 14 | How much area was revisited? | **SUPPORTED** | `D1`: `α=1.0 m² (1)`, `β=10.0 m² (11)`, `γ=5.0 m² (5)`. |
| 15 | What was the coverage efficiency per metre travelled? | **SUPPORTED** | `D1`: `α=0.8022`, `β=0.7911`, `γ=0.8424 m²/m`. |
| 16 | Were all vehicle footprints contained inside active regions? | **NOT SUPPORTED** | `6` robot-sessions had APF-induced excursions (`0.04–10.51 m`, `fig20`). |
| 17 | Minimum synchronized inter-robot polygon clearance? | **SUPPORTED** | `36.5573 m` (`B1_ab_42_101`, `alpha_beta`). |
| 18 | Did any robot experience physical immobilization or oscillation? | **INCONCLUSIVE** | Beta looped at `1.0%` coverage in steep dune pocket during `D1`; no WatchdogV3 termination fired. |
| 19 | Did natural obstacles cause any confirmed failure? | **SUPPORTED** | `160` Nav2/APF `ABORTED` actions concentrated in steep dune/scrub Region B (`β=121`). |
| 20 | Was ground truth completely excluded from autonomous navigation inputs? | **SUPPORTED** | Production SBLP reads `map->base_footprint` TF + costmap only; GT strictly read-only. |
| 21 | Percentage of TF measurements using exact acquisition-time transforms? | **SUPPORTED** | Alpha `100.0%` (`A1–D1`); `E` `88–96%` all bots; Beta/Gamma `~1–8%` moving multi-bot. |
| 22 | Was Gamma telemetry loss correctly detected? | **SUPPORTED** | `E3`: `stale_detected=True` (`3.158 s` age) after `0.636 s` PG teardown. |
| 23 | Did Alpha and Beta continue independently during Gamma interruption? | **SUPPORTED** | `E1/E3`: `alpha_beta_remained_live={True, True}` (`0.000 / 0.009 s` IMU age). |
| 24 | Was Gamma successfully restored? | **SUPPORTED** | `E4`: `recovery_clean=True` (`1` IMU, `1` `cmd_vel` pub per robot). |
| 25 | What explains the Task 48 abnormal IMU events? | **PARTIALLY SUPPORTED** | `S1/gamma` (3 spikes) = `0.75 m` spawn-drop landing impact; `S3/alpha` (1 spike) inconclusive. |
| 26 | Sustained 3-robot RTF during genuine async SBLP navigation? | **SUPPORTED** | `0.6552–0.6633` (`C1–C3` + `D1`). |
| 27 | Did separate-process replay reproduce every recorded campaign outcome? | **NOT SUPPORTED** | `23/23` synthetic tests OK; live flagged teardown `session_duration_mismatch` + `D1/γ` stop + `E` watchdog. |
| 28 | Which claims remain unsupported? | **SUPPORTED** | Autonomous region allocation, occluded sensor coverage, strict APF geofence containment, `100%` Beta/Gamma exact TF. |
| 29 | Is independent three-robot stochastic navigation demonstrated? | **SUPPORTED** | Yes — `262` genuine async SBLP waypoints, rotated seeds, `13.4–40.9 m` RMSD diversity. |
| 30 | Ready for autonomous region allocation & coordinated coverage management? | **PARTIALLY SUPPORTED** | Fix APF boundary enforcement, `E5` burst schema, `pose.jsonl` snapshot ordering, and Beta/Gamma TF lag first. |
