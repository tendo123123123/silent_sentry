# Task 44 — Long-Range Localization Error Decomposition, Physical Goal Overshoot and Initial Dual-Robot Simulation Isolation

- **Baseline commit:** `b7d229826dcf19a6b2fb746409084df7de870011` (Task 43 M2)
- **Milestone 1 commit:** `08dee0f59476e62ea6e0c08b32e266627d6ec96f` (strict replay v3 + configurable `zero_delta_debounce_s`)
- **Localization profile:** `task24`
- **Adopted fix:** `zero_delta_debounce_s = 0.10` (default remains `0.0` for exact legacy compatibility)

## Summary of Key Results

- **P0 Independent Audit (`independent_audit.csv`):** All 12 Task 43 external review findings confirmed (`CONFIRMED`) directly against raw recordings and source code.
- **P1 Strict Replay v3 (`task44_replay_verify.py`):** Closes all 8 corruption classes missed by v2 (`test_task44_integrity.py`). **5/5** live P6 production SBLP sessions pass separate-process CLI replay verification (`ok: true`, `errors: []`, `stop_replay_verified: true`).
- **P2/P3 Root Cause of Long-Range Overshoot:**
  - Across all 7 Task 43 first legs, `terra_path / GT_path = 0.8619–0.8862` (`−11.4%` to `−13.8%`), while `fuser_odom / terra = 0.9996–1.0007`.
  - **Cause 1 (~−4.4%):** Bekker sinkage model uses `r_eff = 0.1673 m` vs Gazebo's rigid non-sinking cylinder `r = 0.1750 m` (`0.9560×`).
  - **Cause 2 (~−8% under full-stack load):** Out-of-phase zero-delta `joint_state_broadcaster` (`100 Hz`) ticks triggered instantaneous `ZUPT` (wiping `filtered_wheel_vel`/`v_true_imu` to `0.0` and spamming `[STALL]`) followed by next-tick `max_wheel_accel` clipping.
  - Sparse westbound TRN (`seed=2026`, `23` applied factors vs `110–129` on `seed=42`) could not overcome this lag, causing Alpha to physically drive `+9.36 m` past the goal before its lagging estimate entered the `2.0 m` goal radius.
- **P4 Controlled Paired A/B (`controlled_route_comparison.csv`, 14 clean runs, 7 pairs across 5 routes incl. unused `heldout_ne`):**
  - `terra/GT` improved on **7/7 pairs (100%)**: `0.9274–0.9422` → `0.9555–0.9678` (matching Bekker `0.9560`).
  - `map_rmse` improved on **6/7 pairs**: including **−19.4%** (`seed42_eb80 r1`), **−17.5%** (`seed2026_wb80 r1`), **−4.9%** (`seed7_ctrl`), and **−36.8%** (`heldout_ne`, `2.2923 → 1.4496 m`).
  - 80 m final physical error (all 4 candidate runs): **`0.3592–0.5572 m`** vs baseline `0.7224–1.2782 m`.
  - Spurious `[STALL]` log lines dropped sharply (`57 → 27`, `59 → 35`, `16 → 0`).
- **P5 Stationary Dual-Robot Isolation (`dual_robot_isolation_results.csv`):** **8/8 PASS** (`D1–D8`), zero cross-talk GIDs between `/alpha/*` and `/beta/*`, isolated `sblp/terminate_session` (`alpha=ACTIVE`, `beta=TERMINATED`). Honest hardware finding: `/beta/imu` drops to `0` native Gazebo publishers on despawn, whereas `/beta/navsat` retains `5` stale native publishers.
- **P6 Genuine Production SBLP Revalidation (`production_sblp_results.csv`, `5` seeds, `513.64 m` GT path):**
  - **14/15** waypoints `SUCCEEDED` (`1` legitimate `WatchdogV3` `oscillating_no_progress` cancel on `T44_s42_r1` W3).
  - **12/14** succeeded waypoints physically arrived `<= 2.0 m` (**3/5** complete `3/3 <= 2.0 m` sessions vs Task 43's `1/7`).
  - `seed=42` W1 physical error: **`3.89–4.15 m` → `0.4235 m`** (`−89.1%`).
  - `seed=2026` W1 physical error: **`9.3917 m` → `0.3958 m`** (`−95.8%`).
  - `cmd_auth_max_gap_s`: **`2.84–3.55 s`** (down from Task 43's `8.25 s` via non-blocking async param dumps).
  - **5/5** sessions `term_stop_verified = True`.
- **P7 Regression Matrix (`regression_test_results.json`, `ROS_DOMAIN_ID=99`):** **453/453 passed** (`84` GTest + `278` `sim_test_supervisor` + `54` `sblp_planner` + `24` `silent_sentry_eval` + `13` `silent_sentry_recorder`).

## Artifacts

- Tables: `independent_audit.csv`, `t43_first_leg_decomposition.csv`, `trn_factor_accounting.csv`, `localization_error_decomposition.csv`, `goal_passage_timeline.csv`, `controlled_route_comparison.csv`, `dual_robot_interface_inventory.csv`, `dual_robot_isolation_results.csv`, `production_sblp_results.csv`
- Summaries: `metrics.json`, `experiment_manifest.json`, `replay_verification.json`, `regression_test_results.json`, `limitations.md`
- Figures: `figures/fig01_p4_terra_ratio_and_rmse.png` through `figures/fig06_p6_production_sblp_summary.png`

## Mandatory 15 Final Verdict Answers

1. **Task 43 findings reproduced?** `SUPPORTED` — 12/12 confirmed (`independent_audit.csv`).
2. **Replay v3 rejects all 8 new corruptions?** `SUPPORTED` — verified in `test_task44_integrity.py` and 5/5 live P6 runs.
3. **Root cause of long-range physical overshoot identified?** `SUPPORTED` — transient zero-delta `ZUPT`/`max_wheel_accel` clipping (~−8% under load) + rigid-wheel vs Bekker `r_eff` mismatch (−4.4%), uncompensated when TRN factors are sparse.
4. **Did fuser introduce the scale lag?** `NOT SUPPORTED` — `fuser/terra = 0.9996–1.0007`; fuser accurately integrates `terramechanic_odom`.
5. **Single-mechanism debounce fix improves odometry scale?** `SUPPORTED` — 7/7 clean P4 pairs improved (`0.9274–0.9422 → 0.9555–0.9678`).
6. **Single-mechanism fix improves global map RMSE without control regression?** `SUPPORTED` — 6/7 P4 pairs improved (incl. −36.8% on unused `heldout_ne`); `seed7_ctrl` stayed `SUCCEEDED <= 2 m` with −4.9% RMSE.
7. **Is the residual −4.4% rigid-wheel offset eliminated?** `NOT SUPPORTED` — intentionally retained as documented Bekker `r_eff=0.1673` vs rigid `r=0.1750` mismatch.
8. **Did P4 eliminate 80 m first-leg goal overshoot?** `SUPPORTED` — all 4/4 candidate 80 m runs finished `0.3592–0.5572 m`.
9. **Did `cmd_auth_max_gap_s` drop substantially below 8 s?** `SUPPORTED` — non-blocking param dumps reduced it to `2.69–3.62 s` across P4/P6.
10. **Did P6 production SBLP maintain backward compatibility with namespace changes?** `SUPPORTED` — 5/5 single-robot sessions launched and executed cleanly with default `namespace=''`.
11. **Did P6 improve production 80 m physical arrivals?** `SUPPORTED` — `seed=42` W1 `3.89–4.15 → 0.42 m`, `seed=2026` W1 `9.39 → 0.40 m`.
12. **Did P5 achieve stationary Alpha/Beta ROS isolation?** `SUPPORTED` — 8/8 `D1–D8` passed with zero cross-talk GIDs and isolated `sblp/terminate_session`.
13. **Are native Gazebo sensor streams leak-free after despawn?** `PARTIALLY SUPPORTED` — `/beta/imu` dropped cleanly to `0`, while `/beta/navsat` retained `5` stale native publishers.
14. **Is simultaneous autonomous dual-robot navigation validated?** `NOT SUPPORTED` — explicitly out of scope (stationary P5 only).
15. **Is the full regression suite green with zero failures?** `SUPPORTED` — 453/453 passed (`ROS_DOMAIN_ID=99`).

## Reproduction Commands

```bash
# P1 / unit tests
ROS_DOMAIN_ID=99 python3 -m pytest -q tools/sim_test_supervisor/test_task44_integrity.py

# P4 paired A/B
python3 -u tools/sim_test_supervisor/task44_p4_campaign.py --routes seed42_eb80,seed2026_wb80,seed101_short,seed7_ctrl,heldout_ne --variants 0.0,0.10 --max-rep 2

# P5 stationary dual-robot isolation
python3 -u tools/sim_test_supervisor/task44_p5_dual_robot.py

# P6 production SBLP revalidation
python3 -u tools/sim_test_supervisor/task44_p6_sblp.py --debounce-s 0.10

# P7 report + replay v3
python3 tools/sim_test_supervisor/task44_report.py
```
