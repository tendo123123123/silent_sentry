# Task 59 — Actuation Integrity, Zero-Motion Root-Cause Isolation, Replay Reproducibility & Initial Manoeuvre Validation

## Overview

- **Starting Task 58 baseline:** `b76f4d3624cb74eacd22078ef71f10b54b93899f`
- **Task 59 M1 commit (P0 audit, Measurement v4, Replay v18):** `5b2dc6accb2e8d585e639bc2f1a6dacbc326a56a`
- **Task 59 M2 commit (EMCON v2, preflight recovery, P5 strict departure, 737/737 regressions):** `f75838cfb0817514d2f9c430ad0235ea89738f56`
- **Reserved unused held-out seeds:** `J4` (`4931/5003/5101`) and `J5` (`5209/5303/5413`) — **strictly untouched** (enforced in `task59_runner.py`).
- **Default promotion:** `t58_a5` is **NOT** promoted to production default.

## Key Results

### 1. Zero-Motion Root Cause Isolated (`54` Live Probe Trials)

- `7/54` (`13.0%`) startup outbound `gz-transport13` blackhole rate inside `ros2_control_node`, closely matching Task 57 (`2/18 = 11.1%`) and Task 58 (`2/18 = 11.1%`).
- `HasConnections()` can return a false-positive `1` while `gz topic -i` prints `No subscribers on topic` (`F4_3bot_norm/beta`).
- In-process `gz_pub_node_` recreation failed `0/2` (`pnode_rv=3`), whereas a fresh OS process (`gz topic -p`) succeeded `4/4` (`gz_p=2.0`) on the exact same Gazebo entities — confirming a process-scoped `NodeShared` singleton failure.
- Process-level active 4-joint preflight check (`bl`, `br`, `fl_steer`, `fr_steer`) in `task59_runner.py` caught and healed `J1_baseline/gamma` live on attempt 1 (`bl=0.0, br=0.0, fl_d=0.0001, fr_d=0.0001` -> restarted -> drove `95.70 m`).

### 2. Controlled Paired `J1–J3` Revalidation (`6 × 600 s`, `18/18` Robot-Runs)

| Configuration | Runs | `<= 2 m` | `<= 1 m` | `path_m` | `moving_s` | `ref_m2` | `mean_iou` | `SAFE_HOLD_s` | `zero_motion` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Task 58 `baseline` (ref) | 9 | 21 | 4 | 880.42 | 2582.10 | — | — | 1182.12 | 0 |
| Task 58 `t58_a5` (ref) | 9 | 26 | 12 | 784.01 | 2087.08 | — | — | 1895.36 | 2 |
| **Task 59 `baseline`** | 9 | 31 | 9 | 1082.59 | 3046.57 | 15564 | 0.7589 | 820.65 | **0** |
| **Task 59 `t59_a3`** | 9 | **41** | **15** | **1224.66** | **3268.27** | **19252** | **0.8501** | 986.55 | **0** |

### 3. Fleet Simultaneous Activity & Safety

- **`MOV_3_VERIFIED_s` pooled (`baseline` -> `t59_a3`):** `351.16 s -> 492.62 s` (`+40.3%`)
- **`MOV_0_VERIFIED_s` pooled (`baseline` -> `t59_a3`):** `92.15 s -> 58.62 s` (`-36.4%`)
- **Geofence crossings:** `0` across all `18/18` robot-runs.
- **Speed-cap violations:** `0` across all `18/18` robot-runs.
- **Final stop verification:** `18/18` verified.
- **EMCON diagnostics:** `18/18` preflight `ok=True` (`1` restart on `J1_baseline/gamma`), `0` actual clamps, `0` invalid pubs, `0` failed pubs.
- **Replay v18 (fresh CLI subprocess):** `6/6 PASS`, `78/78` TA dispatches audited (`J1_t59_a3: 29/29`, `J2_t59_a3: 27/27`, `J3_t59_a3: 22/22`, baselines `0/0`), `0` errors.
- **Cross-file consistency (`v3`):** `6/6 PASS`.
- **Regression matrix (`ROS_DOMAIN_ID=99`, XML-backed):** `737/737` passed (`0` failed, `0` skipped) across all 10 suites, plus `25/25` Task 59 unit tests.
- **Post-campaign world health:** `thar_desert` running and advancing (`RTF = 0.9998`, `iterations = 32,299,931`), `alpha/beta/gamma` absent, native IMU leak count = `0` (`alpha_imu=0, beta_imu=0, gamma_imu=0`).

## Documents

- [independent_audit.md](independent_audit.md) — `18/18` P0 audit verification
- [actuation_pipeline.md](actuation_pipeline.md) — end-to-end command/feedback path & safeguards
- [root_cause_analysis.md](root_cause_analysis.md) — 54-trial causal isolation of `gz-transport13` `NodeShared`
- [mobility_feasibility.md](mobility_feasibility.md) — P5 strict initial departure fix (`NO_FEASIBLE_TESTED_DEPARTURE`)
- [measurement_contract.md](measurement_contract.md) — standalone `Replay v18` & Measurement v4 contract
- [limitations.md](limitations.md) — honest negative findings, recovery caveats, and deferred work

## Reproduction Commands

```bash
# Unit & regression suites
ROS_DOMAIN_ID=99 pytest -q tools/sim_test_supervisor/test_task59_integrity.py
python3 tools/sim_test_supervisor/run_task59_regressions.py

# Paired live J1-J3 campaign (J4/J5 strictly guarded)
python3 tools/sim_test_supervisor/task59_runner.py \
  --specs J1:baseline:600,J1:t59_a3:600,J2:t59_a3:600,J2:baseline:600,J3:baseline:600,J3:t59_a3:600

# Standalone fresh-process Replay v18 & report generation
python3 tools/sim_test_supervisor/task59_replay_v18.py <session_dir>
python3 tools/sim_test_supervisor/task59_report.py --campaign-dir <campaign_dir>
```
