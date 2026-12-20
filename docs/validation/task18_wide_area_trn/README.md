# Task 18 — Wide-Area Terrain Localization Robustness & Anisotropic Posterior Handling

**Baseline:** `9b6fa59` (Task 17) · **Diagnostics:** `58fe5ed` · **Frozen Candidate:** `fd31b99`  
**Environment:** Gazebo Harmonic · Bullet-Featherstone (100 Hz) · ROS 2 Jazzy · `thar_desert` · `alpha` (headless)  
**Primary question:** *Does Task 18 terrain localization provide a repeatable held-out benefit over filtered odometry?*  
**Honest answer:** **`INCONCLUSIVE` (major robustness gain over Task 17; beats `/terramechanic_odom` by `2–3×` on wide routes; beats `/odometry/filtered` on `3/4` held-out runs in spawn-aligned RMSE, `1/4` world-frame + `1/4` tied within `8 mm`).**

## Frozen Candidate Changes (`fd31b99`, calibrated on Task 17 CAL runs only)
1. **Anisotropic posterior eigen-gating (`ugv_trn`):** Computes `(lam_major, lam_minor, anisotropy, major_axis_deg)` of the planar weighted covariance `C`. Rejects ambiguous/elongated ridges (`max_posterior_lambda_major = 2.0`, `max_posterior_anisotropy = 5.0`, `max_match_residual_m = 0.12`).
2. **Prior-weight preservation on rejection (`ugv_trn`):** Fixed the bug where `!unambiguous` observations still overwrote `particles_[i].weight` and called `systematic_resample()`.
3. **Decoupled non-magnetometer AHRS yaw (`ugv_estimation`):** Set `ahrs_yaw_sigma = 1e6` (roll/pitch remain anchored to gravity at `0.05 rad`), stopping the local `0°` AHRS prior from fighting TRN's world-frame yaw (`+4.454°` spawn heading). Zero ground truth used.
4. **Strict SPD covariance check (`ugv_estimation`):** Symmetrizes and rejects non-positive-definite TRN covariances before calling GTSAM.

## Full Results (`comparison_table.csv`)

| Suite / Run | Term. | Sim (s) | GT Dist (m) | Terra RMSE | Filt RMSE | Map World RMSE | Map Max | Map Final | Map Spawn RMSE | Yaw Map/Filt (deg) | Acc/Eval (RejA) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T17 `fixed_E_mixed_600s` | `completed` | 600.0 | 102.50 | 0.3345 | 0.3413 | 0.3817 | 0.8227 | 0.1013 | 0.2949 | 3.54 / 0.15 | 174/174 (0) |
| T17 `fixed_F_mixed_repeat_600s` | `completed` | 600.0 | 102.20 | 0.2610 | 0.2805 | 0.4007 | 0.8701 | 0.0813 | 0.2893 | 3.48 / 0.16 | 176/176 (0) |
| T17 `holdout_E_mixed_600s` | `osc_no_prog` | 252.9 | 67.28 | 3.4963 | 1.7167 | 2.7322 | 6.2603 | 5.2161 | 2.2165 | 3.34 / 1.01 | 112/112 (0) |
| T17 `holdout_F_wide_360s` | `osc_no_prog` | 237.3 | 83.12 | 4.1102 | 1.3584 | 1.8317 | 6.4026 | 6.4026 | 2.0166 | 3.77 / 1.05 | 150/150 (0) |
| **T18 `cal_E_mixed_600s`** | `completed` | 600.0 | 102.12 | 0.4188 | 0.3691 | 0.4423 | 0.8963 | 0.2372 | **0.3428** | **1.64** / 0.15 | 176/176 (0) |
| **T18 `cal_ridge_300s`** | `completed` | 300.0 | 73.73 | 5.2596 | 2.6075 | **2.4332** | 3.7008 | 3.6341 | 3.0039 | 2.59 / 1.55 | 27/249 (61) |
| **T18 `H1_holdout_mixed_600s`** | `osc_no_prog` | 152.2 | 30.66 | 3.6055 | 1.4307 | 1.4965 | 2.7054 | 2.3480 | **1.3495** | 3.13 / 0.16 | 21/52 (31) |
| **T18 `H2_holdout_wide_360s`** | `completed` | 360.0 | 130.94 | 2.7722 | 1.3833 | 1.3912 | 2.3471 | 1.6693 | 2.1948 | **1.84 / 2.83** | 130/290 (58) |
| **T18 `H3_wide_loop_360s`** | `osc_no_prog` | 215.3 | 59.33 | 4.8429 | 1.7374 | **1.5423** | 2.3327 | 1.3234 | **1.3921** | 3.18 / 0.27 | 85/137 (3) |
| **T18 `H4_mixed_repeat_600s`** | `completed` | 600.0 | 102.41 | 0.3232 | 0.3326 | 0.4093 | 0.8980 | **0.0296** | **0.3077** | **1.77** / 0.18 | 177/177 (0) |

*Note: `H1` (`152.2 s`) and `H3` (`215.3 s`) were halted safely by Watchdog v3 (`oscillating_no_progress`) on terrain snags. `H3` reported `stop_verification_timeout` with residual wheel velocity `2.219 rad/s` on exit. All 6 Task 18 runs reported `bad_counts={}`, `dup_stamp_counts={}`, `ooo_stamp_counts={}`, `clock_resets=0`, `tf_conflicts={}`.*

## Key Quantitative Findings
- **Aperture problem confirmed:** Median angle between weak terrain-gradient axis and posterior major uncertainty axis = **`15.6°`** (`7.9°` on `holdout_E`, `11.5°` on `holdout_F_wide`).
- **Covariance consistency:** Task 17 calibration runs were slightly underconfident (`mean_nis = 0.78–1.26`), whereas held-out wide routes were severely overconfident (`mean_nis = 15.27` on `holdout_E`, `8.60` on `holdout_F_wide`).
- **Confidence precision/recall (CAL-tuned, zero holdout tuning):** `res<=0.12 & lam_major<=2.0 & aniso<=5.0` kept `99.3%` of CAL fixes (`P=1.000`) and cut holdout false positives by `-65.4%` (`127 → 44`, `P: 0.515 → 0.699`).
- **Runtime & iSAM2 memory (`n=1,944` samples):** Median `opt_ms = 3.19 ms`, median `TRN eval = 33.38 ms`; linear fit `RSS_MiB = 38.3 + 0.118 * keyframes` (1-hr extrapolation ~`166 MiB` at `0.3 Hz`, ~`81 MiB` at `0.1 Hz`).
- **Tests:** `178/178` passed (`101` CTest + `24` eval + `13` recorder + `40` supervisor).

*Large raw JSONL/LocalDEM streams remain local under `runs/` (excluded from git).*
