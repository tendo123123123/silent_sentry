# Task 24 — Integrated Autonomous Navigation, Vertical-State Consistency, Command Authority & Closed-Loop Gazebo Validation

**Code commit:** `1ca524c365a7e4c683cf349f2e9fc1f9a946d2dd` · **Starting HEAD:** `13f02251ccca76138b2ece34425220b580551764`
**Environment:** ROS 2 Jazzy · Gazebo Harmonic · Bullet-Featherstone (100 Hz) · `thar_desert` (persistent headless) · `alpha` · `localization_profile:=task24`
**Unique regression tests (`ROS_DOMAIN_ID=99`):** **`230 / 230` passed** (`65` unique C++ GTests + `165` unique pytest; `7` CTest wrappers excluded; `0` failed, `0` errors, `0` skipped; `+6` vs Task 23's `224`).

---

## Executive Results

### 1. Single `/cmd_vel` Command Authority & TF Integrity (`11 / 11` Nav2/SBLP Sessions)
- Added `('cmd_vel', 'cmd_vel_nav')` remap on `behavior_server` in `nav2_trn.launch.py` (`1ca524c`), matching `navigation.launch.py:315`.
- Replaced ad-hoc smoke script with read-only `nav_supervisor.py` (creates `/cmd_vel` publisher **only** if supervisory stop is explicitly invoked) + independent `verify_sustained_stop()`.
- Across all **`11 / 11`** closed-loop runs (`A1–A6`, `B1–B2`, `C1–C3`):
  - **`publishers = ["/velocity_smoother"]`**, **`single_authorized = True`**, **`authority_violation_count = 0`**, **`tf_multi_parent_conflicts = {}`**.

### 2. Closed-Loop Nav2 + Sequential Multi-Goal + Seeded SBLP Campaign
| Group | Runs | Goal / WP Outcome | Physical Error (m) | Stop Verification |
|---|---|---|---:|---|
| **A (Direct Nav2)** | `A1–A3 (6,6)`, `A4 (10,0)`, `A5 (6,-6)` | **`5 / 5` `succeeded`** | `0.5518–1.7331` (mean `1.0067`) | `5 / 5` `verified_stopped` (`sup_zero=False`, `0.0–1.1e-5 rad/s`) |
| **A (Mid-Goal Cancel)** | `A6 (10,6)`, cancel `@ 10.0 s` | **`1 / 1` `canceled`** | stopped `0.41 s` post-cancel (`0.0803 m` coast) | `1 / 1` `verified_stopped` (`sup_zero=False`, `0.0 rad/s`) |
| **B (Sequential 3-Goal)** | `B1`, `B2` (`(6,6)→(0,12)→(-6,4)`) | **`6 / 6` `succeeded`** | `B1: 0.75, 1.73, 1.42` · `B2: 0.59, 2.01, 1.64` | `2 / 2` `verified_stopped` (`sup_zero=False`, `0.0–1.2e-5 rad/s`) |
| **C (Seeded SBLP)** | `C1 (42)`, `C2 (101)`, `C3 (2026)`, `120 s` | `2` terrain-gated Lévy WPs each (`6` total) | — (bounded `120 s` patrols) | `0 / 3` (`wheel_not_sustained`: `sblp_goal_generator` re-dispatched WP #2 after `CancelGoal`!) |

- **Combined direct + sequential goals (`A1–A5`, `B1–B2`):** **`11 / 11` `succeeded` (`100%`)**, **`10 / 11` ≤ `2.0 m` physical** (`B2:G2` honestly hit `2.0074 m`), **`5 / 11` ≤ `1.0 m`**, mean physical error **`1.1969 m`**, mean estimated error **`1.9819 m`** (`xy_goal_tolerance = 2.0 m`), mean localization discrepancy **`1.0723 m`**.
- **Honest SBLP teardown finding:** In `C1–C3`, canceling the active Nav2 goal at `120 s` caused `sblp_goal_generator` (still running until process-group teardown) to dispatch a new waypoint at `120.16–120.84 s`, competing with the supervisory zero stop. `verify_sustained_stop()` correctly refused to rubber-stamp those stops (`wheel_sustained_s = 0.00, 0.29, 0.96 s < 1.0 s`, while `chassis_sustained_s = 3.84–3.98 s`).

### 3. SE(3) Vertical-State Consistency Fix (`align_trn_rp_to_ahrs=true` + `use_trn_z_prior=false`)
- **Root cause confirmed:** Constructing planar `trn_pose` (`roll=0, pitch=0`) caused GTSAM `PriorFactor<Pose3>` `Logmap` (`J_l^{-1}(Δω)·Δt`) to leak horizontal TRN corrections into Z on `12–25°` dune slopes.
- **Offline replay across all 9 Task 22 streams (`vertical_rp_align_ablation.csv`):** Slashed Z RMSE on **`7 / 9`** streams (`-28%` to `-84%`) AND improved XY RMSE on **`8 / 9`** streams vs unaligned `noz`:
  - `T22_dev_ho_n2_360s`: Z **`1.5200 → 0.2412 m` (`-84.1%`)**, XY **`1.6085 → 1.3851 m` (`-13.9%`)**.
  - `T22_dev_fresh_sw_420s`: Z **`0.1951 → 0.0983 m`** (`4.2×` lower than T22 `0.4097 m`).
  - `T22_rep_ext_nw_480s`: Z **`0.8597 → 0.3439 m`** (`3.5×` lower than T22 `1.2039 m`).
  - `T22_unseen_nw_serp_480s`: Z **`0.4219 → 0.2215 m`** (`3.5×` lower than T22 `0.7677 m`).
- **Direct live Gazebo verification (`T24_dev_ext_nw_480s`, `480.02 s`, `completed`, `verified_stopped`, `resid=3.23e-10 rad/s`, `bad: {}`):**
  - World XY RMSE: **`1.0738 m`** (`-61.9%` vs `filt_se2 2.8156 m`; consistent with T22 `1.1188 m` / T23 `1.0373 m`).
  - **Live keyframe `opt_xyzy[2]` Z RMSE (`fuser_correction_diags.jsonl`):** **`0.6290 m`** (max `1.3468 m`) vs T22 **`1.0705 m`** (max `2.2598 m`, **`-41.2%`**) and T23 **`0.8520 m`** (max `1.7477 m`, **`-26.2%`**) — matching our offline replay prediction (`0.6174 m`) within **`1.16 cm`**!

### 4. Pure Sensor-Only `LocalDEM` Equivalence (`0` GT!)
- Live capture (`180` `/scan/points` scans, `36` `/elevation_map/local_dem` frames, `/imu/data_filtered`, `/odometry/filtered` only — **zero GT**) replayed through production C++ `dem_replay_cli`:
  - `live_valid_cells = 400`, `replay_valid_cells = 400`, **`mask_iou = 1.0000`**, **`mean_abs_diff_m = 0.00055 m` (`0.55 mm`)**, **`max_abs_diff_m = 0.00132 m` (`1.32 mm`)**.

### 5. Independent Task 23 Audit (`10 / 10` Confirmed) & Immobilization Forensics
- All 10 Task 23 audit findings confirmed (`task23_independent_audit.csv`): `D_t22` vs `C_common_kf` (`XY=8/9, yaw=9/9, Z=0/9, RPE5=0/9, RPE10=1/9`), true `fresh_sw` first post-outage event `idx=16` (`-1.4808 m` 10 s mean / `-0.12023 m` global RMSE — **`2.6×`** larger than `idx=17`), `T22_dev_ext_nw_480s` TF lever-arm decomposition (`origin=6.2895 m`, `rot=5.905°`, **`induced_at_rover=0.5161 m`**), blank Task 23 `fig17` fixed (`T21_dev_E_mixed_600s` in `fig02`), and all 3 Task 23 unseen scripted halts forensically characterized (`immobilization_analysis.csv`).

---

## Key Supporting Files
- [confirmed_defects.md](confirmed_defects.md) · [vertical_coordinate_contract.md](vertical_coordinate_contract.md) · [limitations.md](limitations.md)
- [metrics.json](metrics.json) · [regression_test_results.json](regression_test_results.json) · [navigation_goal_results.csv](navigation_goal_results.csv) · [navigation_success_summary.csv](navigation_success_summary.csv)
- [command_authority_audit.csv](command_authority_audit.csv) · [stop_verification_results.csv](stop_verification_results.csv) · [sblp_waypoint_results.csv](sblp_waypoint_results.csv) · [vertical_rp_align_ablation.csv](vertical_rp_align_ablation.csv)
- [task23_independent_audit.csv](task23_independent_audit.csv) · [counterfactual_results.csv](counterfactual_results.csv) · [tf_continuity.csv](tf_continuity.csv) · [immobilization_analysis.csv](immobilization_analysis.csv) · [sensor_only_dem_equivalence.csv](sensor_only_dem_equivalence.csv)
- **Reproduce report:** `python3 tools/sim_test_supervisor/task24_report.py`
- **Recommended launch profile:** `ros2 launch ugv_localization terramechanic_localization.launch.py bot_name:=alpha use_sim_time:=true localization_profile:=task24`
- Raw local recordings (`runs/`, `sensor_dem/`, `_audit_cf_*`, `_rp_test/`) remain excluded from Git.
