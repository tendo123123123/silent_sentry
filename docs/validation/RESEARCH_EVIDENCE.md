# Silent Sentry — Research Evidence Summary (Tasks 01–04)

**Date:** 2026-12-20 · **Repo HEAD:** `0b56a25` (PR #10, merging `917e93c`)  
**Sources:** [REPRODUCIBILITY_AUDIT.md](REPRODUCIBILITY_AUDIT.md), [MEASUREMENT_VALIDATION.md](MEASUREMENT_VALIDATION.md), [EVALUATION_FRAMEWORK_REVIEW.md](EVALUATION_FRAMEWORK_REVIEW.md), [RECORDER_VALIDATION.md](RECORDER_VALIDATION.md).

---

## 1. Implemented Functionality (Code-Verified)

- **Robot stack (`src/`):** ROS 2 Jazzy + Gazebo Harmonic (`thar_desert.sdf`, `bullet` / `gz-physics7-bullet-featherstone-plugin`, 100 Hz step), `ugv_local_dem` (20×20 m @ 1 m rolling DEM, 2 Hz), `ugv_trn` (800-particle PF: offset-adjusted Gaussian RMS-residual weights `sigma=0.6 m`, shifted NCC `(ncc+1)/2` quality/gate, entropy/residual/mode-mass gates), `ugv_estimation` (GTSAM iSAM2, publishes both `map→odom` and `odom→base_footprint`, hardcoded `trn_cov_scale=0.1`, roll/pitch `1e6`), `ugv_obstacle`, `bot_navigation` (`GoalToPath` + APF + Ackermann swept arcs), `sblp_planner` (Sector B `[-150, 150]^2`, terrain-gated Lévy goals).
- **Ground-truth isolation:** `/ground_truth/pose` is bridged only to `odom_visualizer_node.py` (not consumed by localization/planning).
- **Research tooling (`tools/`):** `silent_sentry_eval` v0.1.0 (frozen, pure Python stdlib) and `silent_sentry_recorder` v0.1.0 (async JSONL ROS 2 recorder + manifest + export adapter + synthetic publishers).
- **Package sync:** `ugv_localization`, `sblp_planner`, and `bot_navigation` rebuilt in Task 01; all 5 YAML configs match `src/` byte-for-byte.

## 2. Verified Software Behaviour (Synthetic / Unit Tests Only)

*Synthetic verification confirms software correctness, not field/simulation localization accuracy.*

- **Robot unit/integration tests (Task 01–02):** 83 passed, 0 failed, 0 skipped (29 C++ gtest via `colcon test`; 48 `sblp_planner` pytest passing under `colcon test --python-testing pytest`; 6 `test_ground_segmentation.py` pytest).
- **Offline evaluator (`tools/silent_sentry_eval/`, Task 02–03):** 24/24 deterministic synthetic tests passed (analytical expectations to `1e-12`). 3× identical CLI runs outside repo cwd produced byte-identical strict RFC 8259 JSON (`sha256=ca024355fa720882`) inside isolated venv with zero ROS/Gazebo imports.
- **ROS 2 recorder (`tools/silent_sentry_recorder/`, Task 04):** 13/13 synthetic ROS 2 tests passed (uniform, multi-rate async, delays, paused/reset sim clock, unstamped, duplicate/out-of-order stamps, NaN/Inf → `null`, `SIGINT`, publisher `SIGKILL`, dir collision, export → frozen evaluator matching `RMSE=√6`).
- **Recorder load benchmark (synthetic):** 500/500 reliable localhost `PoseStamped` msgs @ 100 Hz, 0 lost, `1.444 s` CPU (`20.15%` wall), `61.88 MiB` peak RSS, `500.5 B/msg`, mean/max inter-arrival discrepancy `0.054 ms / 1.409 ms`.

## 3. Historical Experimental Observations (Pre-Task-01 Legacy Runs)

All historical runs used random SBLP seed `-1` and legacy async 2 Hz `record.py` (no source header stamps). **`odom_x/odom_y` = `/odometry/filtered`, NOT raw `/terramechanic_odom`.** No statistical significance or controlled A/B gain is claimed.

| Run | Provenance / Scope | `n` | GT len (m) | Map RMSE (m) | Map max (m) | Map p95 (m) | Map end (m) | Filtered-odom RMSE / max (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `20261021_reactive_sblp/validation` | Full CSV (`sim_s`) | 590 | 82.74 | 7.62 | 17.29 | 13.45 | 17.29 | 8.27 / 20.63 |
| `20261021_reactive_sblp/terrain_fixed` | Full CSV (`sim_s`) | 337 | 33.74 | 5.40 | 7.88 | 7.56 | 7.88 | 5.15 / 9.46 |
| `20261021_gui_5min` | Full CSV (`sim_s`; 2/19 goals ok) | 619 | 72.38 | 7.15 | 9.24 | 8.80 | 8.80 | 4.83 / 5.76 |
| `20261021_ackermann_arcs` | Full CSV (`sim_s`; `metrics.json`) | 492 | 78.85 | 10.28 | 21.06 | 19.44 | 18.69 | 7.96 / 16.21 |
| `20261022_trn/diagnostic_geometry` | Full CSV (`sim_s`; pre-TF fix) | 178 | 28.28 | 1.83 | 2.87 | 2.79 | 2.87 | 1.70 / 2.73 |
| `20261022_trn` (108 m patrol) | Full CSV (`sim_s`) | 663 | 108.32 | 2.29 | 4.00 | 3.84 | 2.30 | 2.52 / 3.74 |
| `20261022_trn` (108 m patrol) | **300 s wall slice** (`test_start_wall.txt`) | 600 | 108.31 | 2.38 | 4.00 | 3.84 | 1.99 | 2.62 / 3.74 |
| `20261022_trn/latest_run` (99 m patrol) | Full CSV (`sim_s`; no `start_wall.txt`) | 623 | 100.89 | 4.11 | 6.97 | 6.62 | 6.62 | 4.86 / 6.92 |
| `20261022_trn/posterior_test/first_attempt` | Full CSV (`sim_s`; aborted, stationary) | 60 | 0.00 | 3.75 | 6.62 | 6.62 | 6.62 | 0.07 / 0.07 |

- **Reported window discrepancy:** `latest_run/metrics.json` reports `99.36 m`, RMSE `4.08 m`, max `6.97 m`, final `6.66 m` (300 s wall slice; exact start unrecoverable). `20261022_trn/README.md` cites `1.98 m` map distance for follow-up goal; `metrics.json` has `1.9955 m`.
- **Overwritten artifact:** `20261022_trn/metrics.json` is an exact SHA-256 duplicate (`f82c22bb8a1a`) of `latest_run/metrics.json`. `20261022_trn/localization.png` suspected overwritten.
- **Physical goal arrival gap:** On the 108.31 m run, 5/5 goals reported `SUCCEEDED` yet only 1/5 was physically ≤ 2 m (`1.70, 3.66, 4.89, 4.95, 4.34 m`). On the 99.36 m follow-up, 1/1 succeeded at `3.45 m` physical (`2.00 m` map).

## 4. Unverified Research Claims

- Full patrol performance of the **current** persistent height-residual particle filter and fuser (the revised Oct 22 run is missing/unrecoverable; `/tmp/silent_sentry_trn/` absent).
- Controlled same-route A/B localization improvement vs. historical runs.
- Calibration of `terrain_residual_sigma_m = 0.6 m`, `trn_cov_scale = 0.1`, and `mode_mass = 0.55`.
- Multi-UGV sector fleet execution (`Alpha`/`Beta`/`Gamma`), RL elastic geofencing, and EMCON radio-silence behavior.
- Exact consistency with external paper manuscript (no `.tex`/`.pdf`/`.docx` manuscript in repo).

## 5. Remaining Measurement Limitations

- No operational simulation run yet recorded with `silent_sentry_recorder`.
- Recorder lacks `TF` (`map→base_footprint`), `LocalDEM`, `PointCloud2`, and `ros2 param dump` capture; 100 Hz zero-loss verified for single reliable localhost topic only.
- Evaluator computes 2D XY error only (`z` and `yaw_rad` not summarized); chord length and endpoint-span coverage warn on gaps; linear interpolation can bridge missing reference points within `2 * max_time_diff_s`.
- Legacy CSVs lack per-message header timestamps (`/ground_truth/pose` is unstamped `Pose`) and raw `/terramechanic_odom`.
- Estimator nodes (`fuser_node.cpp:169`, `trn_node.cpp:154`) use `create_wall_timer` even under `use_sim_time:=true`; `obstacle_node.cpp:81-85` retains stale `/trn/match_quality`.
- `docs/validation/reconciliation_20261220/*.json` contain machine-specific absolute paths (excluded from staging).
