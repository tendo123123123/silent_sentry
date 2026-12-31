# Task 21 — Confirmed Defects and Verified Fixes

1. **Dual clock reads & timestamp-only event joins (`CONFIRMED & FIXED`, `adce828`)**
   - Task 20 `trn_node.cpp` read `this->get_clock()->now()` separately for `/trn/eval_diag` and `/trn/global_correction`, and `eval_se2.py` joined by timestamp without checking event origin.
   - Exact Task 20 reproduction: across `598` matcher-accepted observations, `15` became `accepted_no_fdiag`, `10` rejected matcher events falsely joined unrelated `local` keyframes, and `1` accepted event (`T20:on_E` `237.16 s`) joined a `local` keyframe (`trn_fac_enabled=False`).
   - **Fix:** `trn_node.cpp` now computes one canonical strictly-unique `corr_pub_ns` shared by `/trn/eval_diag` and `/trn/global_correction.header.stamp` (plus `grid_id`, `eval_id`, `corr_id`). `eval_se2.py` strictly forbids rejected observations from joining any fuser event and strictly filters fuser events to TRN-origin (`src in ("trn","trn_gated")`).
   - **Verification:** `9/9` deterministic tests pass (`test_event_association.py`). Historical Task 20 re-audit drops false joins `10 → 0` and disabled joins `1 → 0` (preserving the `16` legacy dual-clock gaps honestly). Across all live valid Task 21 Gazebo runs: **`506 / 506` (`100.00%`) `exact_pub_stamp`**, **`0` `accepted_no_fdiag`**, **`0` false joins**, **`0` unmatched TRN events**.

2. **Slope-gravity leakage into slip detector (`CONFIRMED & FIXED`, `85c5820`)**
   - Verified Gazebo Harmonic + Madgwick ROS convention on stationary `T20:on_E` (`2–20 s`, `pitch=-1.96°, roll=-5.54°`): `a_meas = [+0.3345, -0.9425, +9.7488]`, `R_wb^T*[0,0,+9.81] = [+0.3355, -0.9469, +9.7584]`, gravity-removed `a_lin = [-0.0010, +0.0044, -0.0097] m/s²`.
   - Raw `msg->linear_acceleration.x` exceeded the `1.5 m/s²` slip threshold purely from gravity beyond `±8.8°` pitch, inflating wheel **std devs** by `25×` (**`625×` variance**: `0.25 → 6.25 m`).
   - **Fix:** Added `gravity_removed_accel_x()` applied **solely** to `accel_accum_` (raw specific force remains untouched in GTSAM `PreintegratedImuMeasurements` — zero double-subtraction), gated by `gravity_compensate_slip` (default `true`).
   - **Verification:** `GravityCompensatedSlip` GTest + `t21_slip_probe.cpp` (`31` pitch + `31` roll + `14` dynamic scenarios). In C++ paired replay, false slips dropped **`3 → 0` (`fresh_N`)**, **`31 → 2` (`ext_nw trn_on`)**, and **`22 → 0` (`ext_nw trn_off`)**. In live Task 21 Gazebo runs: **`0` slip flags across all valid runs!**

3. **Mahalanobis innovation distance reset on local keyframes (`CONFIRMED & FIXED`, `85c5820`)**
   - In `T20:ho_ne`, after slope false-slip caused `~3 m` parked drift (`kf=101..114`, `wd=[0,0,0]`, `slp=True`), `dist_since_kf` reset on **every `2.0 s` local keyframe**, locking `mahal=7.642 > 5.0` permanently across all `57/57` subsequent valid TRN updates (RMSE `4.5973 m`).
   - **Fix:** Separated `odom_at_last_trn_kf_` from `odom_at_last_keyframe_` (`accumulate_mahal_dist_across_local_kfs: true`). Kept `max_trn_innovation_mahal = 5.0` unchanged.
   - **Verification:** Live `T21:ho_ne` dropped from **`4.5973 → 1.3010 m` (`-71.7%`)**, max **`6.9519 → 2.0829 m`**, final **`6.0987 → 0.9196 m`**, TRN factors **`61 → 123`**, Mahalanobis lockouts **`57 → 0`**, beating `filt_se2` (`1.8130 m`) by **`-28.2%`**.

4. **Task 19 published-pose vs stale internal `prev_opt` mislabeling (`CONFIRMED & RECONCILED`)**
   - On `T19:fresh_N` `t=125.14 s` (`eval=420`), Task 20 cited stale `prev_opt` (`15.65 s` old, **`6.627 m`**) instead of the actual published `map` pose pre-event (**`1.393 m`**, matching Fig 17). Unguarded `pred_imu` was `24.934 m`, `corr=1.043 m`, `opt=0.991 m`. All 8 historical `mean_res > 0.12 m` events are reconciled in Fig 17.

5. **Live ROS replay wall-timer nondeterminism (`CONFIRMED & FIXED`, `10502aa`)**
   - `fuser_node` checks `local_keyframe_period_s` inside a `20 ms` wall timer, so on the identical `fresh_N trn_off` stream live ROS produced `94/94` KFs (`20×`), `93` (`40×`), and `90/88` (`80×`) vs exact `99` sim-time KFs.
   - **Fix:** Added pure C++ ROS-independent `fuser_replay_cli` (`100%` bit-for-bit identical SHA-256 across repeats and `trn_off == no_trn_pub` on all 3 streams in `0.4–1.6 s`).

6. **Headless `odom_visualizer` 1-core CPU overhead (`CONFIRMED & FIXED`, `c52c1d8`, `61fbb5d`)**
   - `odom_visualizer` consumed `107.5%` CPU (`143 MiB` RSS) in `T20:on_E`. Added `launch_visualizer:=false` (default `true` preserves normal visualization), reducing overhead to `0%` in headless runs. *(Initial edit accidentally gated `terramech_odom_node` too; immediately caught, preserved as `invalid_no_terramech_*`, fixed in `61fbb5d`, and enforced with a `/terramechanic_odom` preflight check.)*

7. **`T20:ho_n2` outage root cause (`CONFIRMED — justified conservative rejection`)**
   - Last accepted at `99.33 s` (`aniso=4.918 < 5.0`); `100.99–164.26 s` entered genuine 1D ridge anisotropy (`lam_maj=2.11–4.89`, `aniso=5.59–9.36`, `ncc=0.91–0.999`, `min_res=0.05–0.11 m`); `165.93–302.80 s` had `162` `rejected_quality_or_residual` (`min_res=0.122–0.254 m` on steep relief `std=0.95–1.45 m`) plus severe ridge-anisotropy bursts (`aniso=30.9–46.9`). Post-end event at `303.46 s` occurred during shutdown drain.

8. **Task 21 domain-0 test interference (`CONFIRMED — isolated & re-run`)**
   - Running `colcon test --packages-select bot_navigation` on default `ROS_DOMAIN_ID=0` simultaneously with live `T21_rep_ext_nw_480s` contaminated `/imu` (`filt_odom` bad_counts=34). Preserved locally as `invalid_domain0_test_interference_T21_rep_ext_nw_480s`, verified `bot_navigation` passes `13/13` on `ROS_DOMAIN_ID=99`, and cleanly re-ran `T21_rep_ext_nw_480s`.
