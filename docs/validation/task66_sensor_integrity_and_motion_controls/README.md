# Task 66 — Sensor Measurement Integrity, Simulator Hygiene & Independent Moving-Odometry Validation

- **Base reference commit:** `7bd986dd09e90e66b59881be496d29d4a97ec67b` (Task 65 M3)
- **Milestones:** M1 `4c1e555de012ac1c66e2b299dd1de21720ac2732` · M2 `e82dfffdb0cffaf8ce600ded03ba0031ea2fb3bf`
- **Frozen:** Task 64 stall-gate thresholds, Task 65 P1.5 re-anchor fix, SBLP/TA-SBLP/APF/geofence/TRN/physics/terrain/manuscript.
- **Held-out isolation:** `J4` and `J5` untouched and unseen. Fleet cap remains `3` robots (`alpha`, `beta`, `gamma`).

## Executive Summary

1. **Task 65 Beta IMU anomaly root cause FOUND, REPRODUCED, and ELIMINATED (`imu_root_cause.md`):**
   - A leftover `/beta/ros_gz_bridge` (`PID 4023450`, `GID 01.10.9d.9f.fa.ca.8d.15.f2.69.e0.23.00.00.1a.03`) from Task 65 P4 stayed alive inside `CYCLONEDDS_URI=file:///tmp/ss_cyclone_fleet3.xml` alongside leftover `/beta/robot_state_publisher` (`PID 4023445`) and hung Task 64 `ros_gz_sim create` (`PID 2642115`).
   - Live reproduction (`before_cleanup_cyclone`): native Gazebo `/beta/imu` was clean (`740/740`, `0` dups, `0` revs, `1` pub); ROS `/beta/imu` received **2× identical copies** (`1358 = 679×2`, `6` reversals, `2` pubs); Madgwick filtered `/beta/imu/data_filtered` propagated **`17` conflicting orientation groups** (max ori diff **`0.7563°`**, `6/6` reversal stamps overlapped conflicts, `max_la_diff=0.0`, `max_av_diff=0.0`).
   - After removing only those 6 leftover Task 64/65 PIDs (`after_cleanup`): **all 4 stages dropped to `0` duplicates, `0` reversals, `1` publisher, `100.0 Hz`** (`fuser_node` `rx=1377, init=1, integrate=1376, dup=0, rev=0, invalid=0, sum_dt_s=13.760 == elapsed_valid_s=13.760`).
2. **Filtered odometry timer causality (`filtered_odom_timestamp_integrity.csv`, `duplicate_payload_analysis.csv`):**
   - Clean `1bot_beta`: `rate_wall=49.99 Hz`, `rate_sim=77.80 Hz`, `231/750` (`30.80%`) dups, `max_mult=11`, `A=65, C=32`, `max_pos_diff=0.0 m`, `max_ori_diff=0.000261°`, `max_twist_diff=0.00043`.
   - Clean `2bot_beta_gamma`: `rate_wall=50.06/49.99 Hz`, `rate_sim=119.21/119.05 Hz`, `53.13%/54.13%` dups, `max_mult=16/17`, `A=49/49, C=15/15`, `max_ori_diff <= 0.001252°`, `max_twist_diff <= 0.00049`.
   - `TRNNode::odom_callback` drops `dt == 0.0` (folding intra-tick deltas into the next `dt > 0` tick); `LocalDEMBuilderNode` and `sblp_node` overwrite with the latest pose.
3. **33 independent `H0–H10 × 3` moving controls on clean `beta` (`independent_motion_controls.csv`):**
   - **`32/33` physically valid** (`3/3` `VALID_STATIONARY`, **`29/30` `VALID_HEALTHY_MOTION`**, `1/30` `H8_reverse_r3` honestly flagged `INSUFFICIENT_PHYSICAL_MOVEMENT` with `gt=0.2496 m` vs `terra=0.9796 m`).
   - **`12/12` turning trials (`H3–H6`)** achieved genuine physical yaw change in the commanded direction (`H3`: `+0.195..+0.423 rad`, `H4`: `-0.415..-0.453 rad`, `H5`: `+0.192..+0.610 rad`, `H6`: `-0.615..-0.628 rad`).
   - **`33/33` trials**: **`0` raw/filtered IMU duplicates, `0` reversals, `0` false gate activations, `0.0000 m` suppressed**.
   - **Four-wheel consistency (`120` live wheel-trials across `30` moving trials):** `FL` mean `8.383`, `FR` mean `7.633`, `BL` mean `10.683`, `BR` mean `10.686 rad`; **`0/30`** had `FR < 0.2×FL`; median `|vel_int - pos_delta| = 0.0087 rad` (max `0.0499 rad`).
   - **Terminal rest (`physical_rest_verification.csv`):** **`31/33` `VERIFIED_REST`** (`>= 1.0 s` continuous pose + 4-wheel overlap; `H0_r2=0.88 s`, `H2_r1=0.07 s` honestly flagged).
4. **Task 65 `M0–M8` matched source-time reanalysis (`gate_active_motion.csv`, `immobilization_confusion_matrix.csv`):**
   - Total matched gate-active GT across all 17 windows: **`0.1245 m`** vs **`17.8081 m`** suppressed phantom input (`0.70%`). `M7_slope_control`: `0.0009 m` during `1.8 s` active gate vs `0.9037 m` whole-fixture travel.
   - `TN=7` (`0` false suppressions on free motion/recovery/stationary), `TP=6` (high-yaw/slope/repeat/start-stop ridge stalls), `FN=4` (straight-line/low-yaw rear-wheel spin `M2_r3, M3 r1–r3`), `FP=0`.
5. **Fresh XML-backed 10-suite regression matrix (`regression_test_results.json`, `ROS_DOMAIN_ID=99`):** **`850/850` passed** (`fail=0, skip=0`), including `11` new Task 66 unit tests in `test_task66_integrity.py`.
6. **Three-robot blocker (`three_robot_stream_integrity.csv`):** Orphan `alpha` (`id=34116`, active `/alpha/imu`) persists in `thar_desert`. No restart was executed without explicit user authorization; `thar_desert` remains healthy and advancing (`RTF=0.998–1.000`, `beta`/`gamma` absent, zero leftover experiment processes).

## Answers to All 20 Final Questions (P10)

| # | Question | Verdict | Evidence |
|---|---|---|---|
| 1 | What caused Beta's 16,160 IMU duplicates? | **SUPPORTED** | Leftover Task 65 P4 `/beta/ros_gz_bridge` (`PID 4023450`) publishing duplicate `/beta/imu` in `ss_cyclone_fleet3.xml` alongside P6's bridge (`2` pubs → exact 2×). |
| 2 | What caused its 318 timestamp reversals? | **SUPPORTED** | Interleaved delivery across the two independent `/beta/ros_gz_bridge` processes (`before_cleanup_cyclone`: `6` revs in `6.78 s`; native gz & post-cleanup: `0` revs). |
| 3 | Was the production estimator affected? | **PARTIALLY SUPPORTED** | `imu_filter_madgwick_node` passed duplicates through and emitted `17` conflicting orientation groups (max `0.7563°`). `fuser_node` `SensorFreshnessState::ingest()` rejected dup/rev stamps before preintegration. |
| 4 | Was Task 65's recording integrity claim justified? | **NOT SUPPORTED** | README Q19 claimed `0` reversals while `stream_completeness.csv` recorded `16,160` dups and `318` revs (`P0.1`). |
| 5 | Are filtered odometry duplicate timestamps resolved or understood? | **PARTIALLY SUPPORTED** | Understood and quantified (`create_wall_timer(20ms)` at `49.99–50.06 Hz` wall time stamped with sim time → `30.80–54.13%` dups); not altered in Task 66. |
| 6 | Do changed same-stamp poses affect actual consumers? | **PARTIALLY SUPPORTED** | `TRNNode::odom_callback` drops `dt == 0.0` (folding deltas into next `dt > 0` tick); `LocalDEMBuilderNode` and `sblp_node` overwrite with latest pose. Stationary diffs tiny (`max_pos=0.0 m, max_ori<=0.00125°`). |
| 7 | Why was Gamma's front-right rotation nearly zero? | **INCONCLUSIVE** | Reproduced (`freeze_506_550 FR=0.008 rad`, `mov_4_target FR=0.004 rad`), not missing/frozen (`mov_2=191.98 rad`). URDF is symmetric and live `beta` had `0/30` low-`FR` trials. Contact/suspension cause unidentifiable without contact-force logs. |
| 8 | Are all four wheel measurements independently validated? | **SUPPORTED** | `120` live `beta` wheel-trials across `30` moving trials: name-mapped, `vel_vs_pos_diff` median `0.0087 rad` (max `0.0499 rad`), `0` missing, `0` frozen. |
| 9 | How many independent healthy-motion trials were completed? | **SUPPORTED** | `33` independent trials executed; **`32/33` physically valid** (`3` stationary, **`29` valid moving**); `H8_reverse_r3` excluded & preserved (`gt=0.2496 m`). |
| 10 | Were genuine healthy left and right turns demonstrated? | **SUPPORTED** | **`12/12`** turning trials (`H3–H6`) achieved genuine physical yaw change in the commanded direction (`+0.192..+0.610 rad` left; `-0.415..-0.628 rad` right). |
| 11 | How often did the gate suppress legitimate physical movement? | **SUPPORTED** | **`0/33`** live `H0–H10` trials and **`0/6`** Task 65 free-motion/recovery windows (`0` false suppressions). |
| 12 | How much physical movement occurred during suppression? | **SUPPORTED** | Live `H0–H10`: **`0.0000 m`**. Task 65 `M0–M8` matched source-time reanalysis: **`0.1245 m`** across `54.3 s` gate-active vs **`17.8081 m`** suppressed phantom input (`M7`: `0.0009 m` vs `0.9037 m` whole-fixture). |
| 13 | How often did immobilization remain undetected? | **SUPPORTED** | **`4/10`** Task 65 immobilized windows (`M2_r3`, `M3 r1–r3` — pure straight-line/low-yaw rear-wheel spin with `|ω_kin| < 0.015`). |
| 14 | Is terminal rest supported by continuous joint evidence? | **SUPPORTED** | **`31/33`** live trials achieved `>= 1.0 s` continuous overlapping pose + 4-wheel rest (`H0_r2=0.88 s`, `H2_r1=0.07 s` honestly flagged). |
| 15 | Are all three robot measurement pipelines independently clean? | **PARTIALLY SUPPORTED** | `beta` (P2/P3/P5) and `gamma` (P3 `2bot`) are clean; **`alpha` is blocked** by orphan entity `id=34116` and active `/alpha/imu`. |
| 16 | Can every published figure be regenerated from retained data? | **SUPPORTED** | Yes — `task66_report.py` reads 100% from machine-generated CSV/JSON/`runs/` with zero hardcoded experimental arrays. |
| 17 | Which Task 65 claims must be withdrawn or qualified? | **SUPPORTED** | See `task65_claim_reclassification.md`: README Q19 `0` reversals (withdrawn), README Q13 `0/169` (withdrawn; `175` moving / `199` w/ `M0`), `M3/M4/M8` (reclassified as immobilization), Figure 03 (withdrawn; hardcoded), P4/P6/P7/P8 script reproducibility (qualified). |
| 18 | Is further localization modification justified by evidence? | **PARTIALLY SUPPORTED** | No change justified for IMU ingestion (process-hygiene defect fixed) or stall-gate thresholds (frozen, `0` false positives). Straight-line spin observability and `create_wall_timer` sim-time coupling remain documented engineering follow-ups. |
| 19 | Is the configuration ready to freeze for Task 67? | **PARTIALLY SUPPORTED** | Measurement/evaluation tooling & clean `beta`/`gamma` pipelines are ready; **3-robot comparative Task 67 requires an authorized `thar_desert` restart first** to clear zombie `alpha`. |
| 20 | What specific unresolved issue prevents proceeding, if any? | **SUPPORTED** | Orphan `alpha` entity (`id=34116`) emitting native `/alpha/imu` + stale `/alpha|beta|gamma/navsat` server registrations pending explicit user authorization to restart `thar_desert`. |

## Artifacts

- Docs: `README.md`, `limitations.md`, `task65_claim_reclassification.md`, `imu_root_cause.md`, `measurement_contract.md`, `reproduction.md`
- JSONs: `metrics.json`, `regression_test_results.json`, `cross_file_consistency.json`
- CSVs (`11`): `task65_targeted_audit.csv`, `simulator_hygiene.csv`, `imu_stream_provenance.csv`, `filtered_odom_timestamp_integrity.csv`, `duplicate_payload_analysis.csv`, `four_wheel_validity.csv`, `independent_motion_controls.csv`, `gate_active_motion.csv`, `immobilization_confusion_matrix.csv`, `three_robot_stream_integrity.csv`, `physical_rest_verification.csv`
- Figures (`14` PNGs): `figures/01_imu_stream_architecture_provenance.png` through `figures/14_regression_results.png`
