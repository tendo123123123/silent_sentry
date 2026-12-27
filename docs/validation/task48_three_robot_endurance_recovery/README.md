# Task 48 — Three-Robot Endurance Recovery, Return-Manoeuvre Diagnosis and Fleet Supervision Integrity

- **Baseline commit:** `b278b97d35987408b7208978ed6b37293696eb6e` (Task 47 M2)
- **Milestone 1 commit:** [`5d0f69e7ab5d4f8ff0aa25a09a375a161f6c1d95`](https://github.com/tendo123123123/silent_sentry/commit/5d0f69e7ab5d4f8ff0aa25a09a375a161f6c1d95) (`task48_motion.py`, `task48_replay_verify.py` v7, `task48_fleet_runner.py`, `test_task48_integrity.py`, `independent_audit.csv`, `confirmed_defects.md`)
- **Milestone 2 commit:** [`6b9db5b99bd0e1f28e27a3dd873aa1fe1e8168ce`](https://github.com/tendo123123123/silent_sentry/commit/6b9db5b99bd0e1f28e27a3dd873aa1fe1e8168ce) (configurable `enable_clear_turn_speed`, `apf/diagnostics`, unit test, `task48_campaign.py`)
- **Fleet cap:** Max **3 robots** (`alpha`, `beta`, `gamma`) in disjoint regions of persistent headless `thar_desert`.
- **Frozen runtime baseline:** `localization_profile:=task24`, `zero_delta_debounce_s:=0.10`, `2.0 m` Nav2 goal tolerance, `use_sim_time:=true`, `launch_rviz:=false`, `launch_visualizer:=false`. Ground truth strictly excluded from production navigation and goal construction.

> **Excluded from Git:** Raw run directories under `runs/` are kept locally only.

## 1. Executive Summary

- **Independent P0 Audit (`independent_audit.csv`):** 16 of 17 external review findings **CONFIRMED**; `P0.17` (Task 47 Alpha `60.263 m/s²` IMU spike) **INCONCLUSIVE** due to missing native Gazebo IMU/contact traces in Task 47.
- **Root Cause of Task 47 Return-Leg Failures (`~148°` turn):**
  1. **Timing bug (`P0.7`, `36.25 s` missing):** Blocking synchronous `evaluate_trajectory_containment` (~`5.65 s/bot × 3` + overlap analysis) halted `/clock` spinning before `E2_L3` dispatch. Stale `t_disp = 66464.05 s` vs real acceptance `66500.30 s` consumed `36.25 s` of the `120 s` budget before Nav2 moved (`120.03 - 36.25 = 83.78 s`). Fixed by running `O(stage)` incremental analysis only — `dispatch_to_accept_s` dropped to **`0.00–0.09 s`**.
  2. **APF creep-speed bottleneck:** `apf_controller.cpp` pins `linear_vel` to `creep_speed = 0.08 m/s` whenever `|desired_heading| >= 90°` (`cos <= 0`), even with wide-open swept Ackermann arcs (`arc_clearance_m = 5.19–5.82 m`, `f_rep = [0, 0]`). **8/8 baseline L3 runs (`Matrix B`: 1/2/3 robots)** and **`A3=90°, A5=148°, A6=175°` (`Matrix A`: Alpha alone)** timed out at `120.05–120.10 s`.
- **Smallest Evidence-Driven Correction (`enable_clear_turn_speed`):** Configurable parameter (**default `false`** preserving exact baseline). When enabled (`clear_turn_speed=0.25 m/s`, `clear_turn_min_clearance=0.5 m`, `clear_turn_heading_deg=60.0°`), wide-open turns maintain `0.25 m/s` at exact `R_min = 3.36 m` (`ω = 0.0744 rad/s`). Obstacle-obstructed turns stay gated OFF (`0` `clear_turn` ticks on `CT_heldout_135`).
- **3 Independent Endurance Sessions (`S1–S3`, fresh entities every session):**
  - **`27/27 SUCCEEDED`** (`100%`), **`27/27` causal stops verified** (`1.09–1.33 s`), **`9/9` complete 3/3 robot routes**, **`3/3` complete 9/9 fleet sessions**!
  - **`19/27` physically `≤ 2.0 m`** (`0/27 ≤ 1.0 m`); the 8 actions slightly past `2.0 m` (`2.0004–2.2195 m`) reflect localized map-frame offset across wide `148°` loops.
  - **`252.7 s` total physical overlap** vs **`154.5 s` goal-directed overlap** (leak-free v2, `≥ 0.05 m/s`, `0.0 s` excluded); min exact SAT polygon clearance **`28.4072 m`** (`beta_gamma`, `S3_L2`); **`0` crossings**, **`0` authority violations**, **`0` fail-closed halts**.
- **Separate-process Replay v7:** **`18/19` live sessions `ok=True`**; the sole non-OK (`matrix_b/B2_beta`) legitimately caught `B2_beta_L3`'s unverified stop (`term_stop_verified=False`, which triggered an honest fail-closed halt). All **29** synthetic corruption mutations (+ 3 clean/canceled controls + SAT/overlap counterexamples) passed (`32/32`).
- **9-Suite `ROS_DOMAIN_ID=99` Regression Matrix:** **`504/504` passed** (`85` GTest XML + `419` pytest, `0` failed, `0` skipped; `+33` over Task 47 baseline `471`).

## 2. Paired Baseline vs Candidate Results (`turn_geometry_results.csv`, `return_leg_failure_analysis.csv`)

| Fixture | Baseline (`clear_turn=OFF`) | Candidate (`clear_turn=ON, 0.25 m/s, clr ≥ 0.5 m`) |
| --- | --- | --- |
| `A1_0deg` (straight) | `SUCCEEDED` (`24.70 s`, `1.5929 m`) | — |
| `A2_45deg` | `SUCCEEDED` (`31.70 s`, `1.0458 m`) | — |
| `A3_90deg` | `CANCELED` (`120.09 s`, `2.7012 m`) | — |
| `A4_135deg` (**real obstacle!**) | `ABORTED` (`41.25 s`, `6.9466 m`, `clr=0.044 m`) | `ABORTED` (`45.65 s`, `7.0858 m`, **`0` `clear_turn` ticks!**) |
| `A5_orig_L3` (`148°`) | `CANCELED` (`120.05 s`, `5.1289 m`) | **`3/3 SUCCEEDED`** (`68.02 / 69.00 / 69.78 s`, `2.22 / 2.21 / 2.18 m`) |
| `A6_175deg` (held-out) | `CANCELED` (`120.10 s`, `9.2374 m`) | **`SUCCEEDED`** (`74.22 s`, **`1.3331 m`**) |

- **Matrix B baseline (`clear_turn=OFF`):** `B1_alpha`, `B2_beta` (`stop_verified=False`, fail-closed halt), `B3_gamma`, `B4_ab`, `B5_abc` → **`0/8` L3 succeeded** (`120.05–120.09 s`, `4.50–5.93 m`). On `B5_abc_L3`, `physical_overlap=120.0 s` vs `goal_directed_overlap=10.2 s` (`8.5%`).
- **Endurance S1–S3 (`clear_turn=ON`, fresh entity IDs `S1: 4716/4758/4842`, `S2: 4884/4926/4968`, `S3: 5010/5052/5094`):** **`9/9` L3 succeeded** (`61.46–68.66 s`, `1.59–2.22 m`), `L3` goal-directed share **`~46.8%`** (`28.7–28.9 s / 61.4–61.7 s`).

## 3. M12 Fault Containment & Recovery (`fault_recovery_results.csv`)

- `last_pre_kill_imu_ns = 72007250000000` · `sig_send_clk_ns = 72007480000000` · `bridge_exit_clk_ns = 72012500000000` (`shutdown_wall_s = 8.6559 s`).
- `queued_pre_kill = 0` · `produced_during_shutdown = 391` (`ros2 run` wrapper kept child bridge alive until `cleanup_owned_group` escalated teardown) · **`received_after_exit = 0`**.
- `alpha_beta_alive = {"alpha": true, "beta": true}` · **`gamma_recovered = true`** · **`recovery_clean = true`** (`1` IMU pub and `1` cmd_vel pub per robot, zero duplicates/cross-talk).
- `final_stale_verdict = false` (measured immediately after the `8.66 s` teardown, `< 1.5 s` after last callback `72011.16 s`).

## 4. Controlled 60 s Resource Scaling (`resource_scaling.csv`, zero concurrent tests)

| Active Robots | Stationary 60 s RTF | Moving 60 s RTF | Robot CPU % (stat / move) | Gz CPU % (stat / move) | Robot RSS MiB (stat / move) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `1.0000` | — | `0.0` | `67.4` | `0.0` |
| `1` (`α`) | `1.0001` | `1.0000` | `199.6 / 197.8` | `72.4 / 72.4` | `1,061.3 / 1,071.0` |
| `2` (`α+β`) | `0.9410` | `0.9381` | `402.9 / 398.3` | `79.0 / 79.1` | `2,245.9 / 2,266.3` |
| `3` (`α+β+γ`) | **`0.6246`** | **`0.6264`** | `551.8 / 535.2` | `85.5 / 85.7` | `3,600.9 / 3,633.8` |

## 5. Sensor Anomalies, TF Coverage & Native Publisher Leaks

- **Transient IMU spikes in `endurance3` (reported without discarding):** 4 unique samples (`S1/gamma`: `71475.54, 71475.57, 71475.63 s` with `|a|=242.51, 127.19, 165.76 m/s²`; `S3/alpha`: `71879.77 s` with `|a|=51.88 m/s²`; cumulative row sum `10` across legs).
- **TF coverage (`tf_coverage.csv`):** `0` exact / `3,316` fallback / `0` unavailable (`0.00%` exact). Fallback is never reported as exact coverage.
- **Post-despawn native Gazebo publishers:** IMU clean (`0/0/0`); **NavSat leaks `+1` per spawn/despawn** (`alpha=92, beta=22, gamma=15` at end of `bench`).

## 6. Answers to the 20 Mandatory Questions

| # | Question | Verdict | Summary |
| --- | --- | :---: | --- |
| 1 | Which Task 47 findings were independently reproduced? | **SUPPORTED** | 16/17 confirmed (`P0.1–P0.16`); `P0.17` inconclusive. |
| 2 | Was WatchdogV3 actively evaluated during navigation? | **SUPPORTED** | Continuous `update(TelemetrySampleV3)` logged in `watchdog_hist` (all 27 endurance actions `OK`). |
| 3 | Is ground truth excluded from all navigation inputs? | **SUPPORTED** | `_make_goal_fixed_yaw` uses predetermined route yaw only; GT raises `ValueError`. |
| 4 | Are edge-only polygon intersections handled correctly? | **SUPPORTED** | Exact SAT returns `0.0` on both P0.4 counterexamples (old returned `0.28` / `1.50`). |
| 5 | Does replay reject all supplied corruption cases? | **SUPPORTED** | Replay v7 rejected all 8 P0.6 + 12 T47 + 9 extra mutations (`32/32` tests). |
| 6 | Why did `E2_L3` terminate after `83.8 s` of accepted time? | **SUPPORTED** | Blocking post-leg analysis froze `/clock` spinning for `36.25 s` pre-dispatch (`66464.05→66500.30`); fixed to `0.00–0.09 s`. |
| 7 | What caused the return-leg failures? | **SUPPORTED** | APF pinned `v=0.08 m/s` on wide-open `≥90°` turns (`clr=5.2–5.8 m`, `f_rep=0`); `A4=135°` separately hit a real obstacle (`clr=0.044 m`). |
| 8 | Does the failure occur with one robot? | **SUPPORTED** | Yes: `A3=90°, A5=148°, A6=175°, B1=α, B2=β, B3=γ` all timed out alone. |
| 9 | Does computational load affect the failure? | **NOT SUPPORTED** | Failure reproduced identically at `n=1` (`RTF=1.0`), `n=2`, and `n=3`; stale clock only shortened Task 47 `E2_L3`. |
| 10 | What engineering correction was justified? | **SUPPORTED** | Configurable `enable_clear_turn_speed` (default `false`, `0.25 m/s`, `clr≥0.5 m`, `|hdg|≥60°`). |
| 11 | Does the correction generalize to held-out turns? | **PARTIALLY SUPPORTED** | Held-out `175°` succeeded (`74.22 s`, `1.33 m`); obstacle-blocked `135°` safely stayed gated OFF and aborted (`45.65 s`). |
| 12 | How many actions succeeded physically within `2 m`? | **SUPPORTED** | `19/27` (`0/27 ≤ 1 m`); 8 actions finished `2.0004–2.2195 m` despite Nav2 `SUCCEEDED` (`2.0 m` est tolerance). |
| 13 | How many complete `9/9` fleet sessions succeeded? | **SUPPORTED** | `3/3` sessions (`9/9` complete 3/3 robot routes, `27/27 SUCCEEDED`). |
| 14 | Were any boundary or command-authority violations recorded? | **SUPPORTED** | **No** (`0` crossings, `cmd_vel_max_pubs=1` across all 27 actions). |
| 15 | Was every terminal stop independently verified? | **PARTIALLY SUPPORTED** | `27/27` verified in `endurance3` (`1.09–1.33 s`); `B2_beta_L3` baseline failed stop verification and halted fail-closed. |
| 16 | What explains the M12 callbacks? | **SUPPORTED** | `0` pre-kill queued, `391` produced during `8.66 s` `ros2 run` wrapper teardown, `0` after bridge exit. |
| 17 | Was Gamma restored without cross-talk? | **SUPPORTED** | `recovery_clean=True`; `alpha/beta` stayed live; `1` IMU and `1` `cmd_vel` pub per robot. |
| 18 | What caused the Alpha IMU anomaly? | **INCONCLUSIVE** | No native Gazebo IMU/contact trace captured in Task 47; 4 new transient spikes logged in Task 48 `endurance3`. |
| 19 | What is sustained moving RTF with three robots? | **SUPPORTED** | `0.6264` (`min 10 s = 0.6193`, `535.2%` robot CPU, `85.7%` gz CPU, `3.63 GiB` robot RSS). |
| 20 | Is the fleet ready for autonomous region allocation? | **PARTIALLY SUPPORTED** | Ready for **bounded 3-robot disjoint navigation**; resolve exact TF (`0%`), NavSat leak (`92/22/15`), and `2.0–2.22 m` loop-return physical offset before autonomous reallocation. |
