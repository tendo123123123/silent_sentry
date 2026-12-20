# Task 01 — Repository and Experimental Reproducibility Audit

**Date:** 2026-12-19  
**Scope:** Read-only audit plus rebuilding stale installed packages (`ugv_localization`, `sblp_planner`, `bot_navigation`). No estimator math, parameters, navigation behavior, historical validation outputs, or tests were modified.

---

## 1. Verified Repository State

- **HEAD:** `0b56a252917ec362b87350344404335567a928db` (`Merge pull request #10 from tendo123123123/main`, merging `917e93c`).
- **Branch:** `main` tracking `origin/main` (at `0b56a25`).
- **Total reachable commits:** 181 (`upstream/main` ends at `21462d1`).
- **Working tree (`git status --short`):**
  - Modified tracked file: `src/2_ugv_fleet_brain/bot_description/config/gz.rviz` (+187/−9) — **preserved untouched**.
  - Untracked: `AGENTS.md`, `docs/validation/`, `frames_2026-09-19_11.54.55.gv`, `frames_2026-09-19_11.54.55.pdf`, `localization_dataset_20260611_181521/`, `localization_dataset_20260701_223342/`, `localization_dataset_20260702_192953/`, `skills-lock.json`.
  - Gitignored: `docs/PROJECT_CONTEXT.md` (`.gitignore:43:/docs/PROJECT_CONTEXT.md`).
- **Active world/sim processes:** None were started or stopped during this audit.

---

## 2. Package & Configuration Synchronization Status

All 17 ROS 2 packages under `src/1_base_station_env` and `src/2_ugv_fleet_brain` were checked (`src/` vs. `build/` and `install/`).

### Findings before rebuild (verified)

| Package | Install layout | Issue found |
|---|---|---|
| `ugv_localization` | Copy (`config/`, `launch/`, `site-packages/`) | **Stale `config/trn_slam.yaml`:** `install/` (`2026-10-22 14:53:13`) lacked all 6 new parameters from `src/` (`2026-10-22 15:54:11`): `min_observation_translation_m`, `min_observation_yaw_rad`, `terrain_residual_sigma_m`, `max_match_residual_m`, `mode_radius_m`, `min_mode_mass`, and carried the old `MAD scoring` header. C++ defaults in `trn_node.cpp` / `trn_core.hpp` matched `src/`, so current behavior matched, but future YAML edits would be silently ignored. |
| `sblp_planner` | Copy (`config/`, `launch/`, `site-packages/`) | **Minor drift:** `install/.../config/sblp_params.yaml` (`2026-10-21 01:45:00`) differed from `src/` (`2026-10-21 15:10:01`) in comments only (lines 26–27). `launch/__pycache__` also differed. |
| `bot_navigation` | Copy (`config/`, `launch/`, `behavior_trees/`, `maps/`, `lib/`) | **Stale C++ library vs. header:** `src/.../include/bot_navigation/apf_controller.hpp` (`2026-10-21 16:39:59`) was newer than `build/bot_navigation/libapf_controller.so` and `install/bot_navigation/lib/libapf_controller.so` (`2026-10-21 16:33:58`), and `libgoal_to_path_bt_node.so` (`2026-10-20 20:00:01`). |
| `ugv_estimation` | Symlinked binary (`fuser_node`) | In sync (`build/install`: `2026-10-22 16:01:11`, newer than `se3_fuser_core.cpp` `15:59:55` and `fuser_node.cpp` `15:03:12`). |
| `ugv_trn` | Symlinked binary (`trn_node`) | In sync (`build/install`: `2026-10-22 16:00:20`, newer than `trn_core.cpp` `15:59:43` and `trn_node.cpp` `15:58:11`). |
| `ugv_local_dem` | Symlinked binary (`dem_builder_node`) | In sync (`2026-10-22 14:55:27`, newer than `dem_builder_core.cpp` `14:53:42`). |
| `ugv_obstacle` | Symlinked binary & config | In sync (`2026-10-21 15:02:31`, newer than `obstacle_core.cpp` `15:01:42`). |
| `base_station_bringup`, `bot_controller`, `bot_description`, `fleet_bringup` | Symlinked configs/launch | No content drift. |
| `emcon_controller`, `emcon_hardware_interface`, `rl_geofencing`, `silent_sentry_interfaces`, `ugv_ackermann_controller`, `ugv_terramechanics` | Copy | No config/launch content diffs detected. |

> **Note:** `ugv_localization/lib/python3.12/site-packages/ugv_localization/` omits `archive/*.py` (9 files); expected per `setup.py` / `find_packages` or archive layout, no impact on active nodes.

### Rebuild & post-rebuild verification (verified)

Rebuilt with:

```bash
source /opt/ros/jazzy/setup.bash && \
colcon build --packages-select ugv_localization sblp_planner bot_navigation --cmake-args -DBUILD_TESTING=ON
```

Result: **3 packages finished [46.3s]** (`ugv_localization` 2.88 s, `sblp_planner` 2.92 s, `bot_navigation` 45.9 s; benign setuptools `tests_require` warning on Python packages).

Post-rebuild `diff -u` verification:
- `trn_slam.yaml`: **EXACT MATCH** (`src/` == `install/`).
- `factor_graph.yaml`: **EXACT MATCH**.
- `terramechanic_odometry.yaml`: **EXACT MATCH**.
- `sblp_params.yaml`: **EXACT MATCH**.
- `nav2_params.yaml`: **EXACT MATCH**.
- `install/bot_navigation/lib/libapf_controller.so`: rebuilt `2026-12-19 23:43:59` (newer than `apf_controller.hpp`).
- `install/bot_navigation/lib/libgoal_to_path_bt_node.so`: rebuilt `2026-12-19 23:43:44`.

**Compiler flags check (verified):** `build/ugv_estimation/CMakeCache.txt`, `build/ugv_trn/CMakeCache.txt`, and `build/bot_navigation/CMakeCache.txt` have empty `CMAKE_BUILD_TYPE` and `CMAKE_CXX_FLAGS`, with `BUILD_TESTING=ON` (consistent with removing `-march=native` in `fd26d41`).

---

## 3. Experimental Evidence Inventory (`docs/validation/`)

Total files inspected: **57** (no files modified or overwritten). Raw MCAP bags also exist in repo root: `localization_dataset_20260611_181521`, `localization_dataset_20260701_223342`, `localization_dataset_20260702_192953` (June–July, predating current architecture).

| Experiment directory | Status | Key files | Full-CSV stats (recomputed) | Notes / Caveats |
|---|---|---|---|---|
| `20261021_reactive_sblp/` | Diagnostic checkpoint (not patrol acceptance) | `README.md`, `validation_trajectory.csv.gz`, `terrain_fixed_trajectory.csv.gz`, `trajectory.png` | `validation`: 590 rows, 294.5 s sim, 82.74 m, map RMS 7.62 m / max 17.29 m; `terrain_fixed`: 337 rows, 168.0 s sim, 33.74 m, map RMS 5.40 m / max 7.88 m | No per-stack logs or `metrics.json` saved. No `wall_s` column. |
| `20261021_gui_5min/` | Completed (failed patrol: 2/19 goals succeeded) | `README.md`, `02..05*.log.gz`, `gazebo_gui.log.gz`, `trajectory.csv.gz`, `useful_logs.txt` | 619 rows, 309.0 s sim, 72.38 m, map RMS 7.15 m / max 9.24 m / end 8.80 m | Pre-arc-avoidance run; 16 ABORTED, 1 active at teardown. No `wall_s` or `metrics.json`. |
| `20261021_ackermann_arcs/` | Completed (fixed goal + patrol) | `README.md`, `02..05*.log.gz`, `fixed_goal.log.gz`, `metrics.json`, `trajectory.csv.gz`, `useful_logs.txt` | 492 rows, 245.5 s sim, 78.85 m, map RMS 10.28 m / max 21.06 m / end 18.69 m, odom RMS 7.96 m / max 16.21 m | `metrics.json` records `max_pose_error_m: 21.059`, `max_recorded_cmd_curvature_per_m: 0.2976`. No `wall_s`. |
| `20261022_trn/diagnostic_geometry/` | Completed short diagnostic (88.5 s sim) | `02..05*.log.gz`, `samples.jsonl.gz`, `trajectory.csv.gz` | 178 rows, 88.5 s sim, 28.28 m, map RMS 1.83 m / max 2.87 m, odom RMS 1.70 m / max 2.73 m | Exposed doubled TF roll/pitch prior to `frame_geometry.hpp` fix. No `wall_s` or `metrics.json`. |
| `20261022_trn/` (top-level) | Completed 5-min patrol (108.31 m run) — **metadata overwritten** | `02..05*.log.gz`, `samples.jsonl.gz`, `trajectory.csv.gz`, `recorder.log.gz`, `test_start_wall.txt`, `build.log`, `tests.log`, `record.py`, `analyze.py`, `summarize.py`, `README.md`, `useful_logs.txt`, `metrics.json`, `localization.png` | Full CSV: 663 rows, 331.0 s sim, 108.32 m, map RMS 2.29 m / max 4.00 m / end 2.30 m, odom RMS 2.52 m / max 3.74 m. (README 300 s slice: 108.31 m, map RMS 2.38 m, max 4.00 m, end 1.99 m.) | `test_start_wall.txt` (`1792661521.89`) falls inside this CSV (`[1792661497.1, 1792661828.1]`). **Top-level `metrics.json` was overwritten by `latest_run`.** |
| `20261022_trn/latest_run/` | Completed 5-min patrol (99.36 m follow-up) | `02..05*.log`, `samples.jsonl`, `trajectory.csv`, `recorder.log`, `metrics.json` | Full CSV: 623 rows, 311.0 s sim, 100.89 m, map RMS 4.11 m / max 6.97 m / end 6.62 m, odom RMS 4.86 m / max 6.92 m. (`metrics.json` 300 s wall slice: 99.36 m, map RMS 4.08 m, max 6.97 m, end 6.66 m.) | `README.md` cites `1.98 m` map distance for the succeeded goal; `metrics.json` actually records `1.9955 m` (~2.00 m). Uncompressed logs (~6.6 MB). |
| `20261022_trn/posterior_test/first_attempt/` | **Aborted startup check** (29.5 s sim) | `02..04*.log`, `recorder.log`, `trajectory.csv` | 60 rows, 29.5 s sim, 0.00 m GT travel, map error `0.53 m → 6.62 m` (end `(-5.50, -3.57)`), odom stayed `(0.000, 0.000)`, GT `(0.032, 0.060)` | Ran `15:56:49`–`15:57:28`, **before** `trn_node` (`16:00:20`) and `fuser_node` (`16:01:11`) rebuilds. No `05_sblp.log` or `samples.jsonl`. No TRN rejection warnings printed. |
| Revised persistent-filter full run | **Missing / unrecoverable** | None | N/A | `/tmp/silent_sentry_trn/` does not exist. Only the historical chat mention (`0.59 m` at 30 s) remains; final metrics, logs, and CSV cannot be recovered. |

### Duplicate / overwritten evidence (verified via SHA-256)

- **Exact duplicate:** `docs/validation/20261022_trn/metrics.json` and `docs/validation/20261022_trn/latest_run/metrics.json` share SHA-256 `f82c22bb8a1a`. Running `summarize.py` (hardcoded `out=Path('docs/validation/20261022_trn')`) overwrote the 108.31 m run's top-level `metrics.json` (and **suspected:** `localization.png` as well, though no copy of the original PNG remains to confirm).

---

## 4. Measurement Validity Audit

Inspected `docs/validation/20261022_trn/record.py`, `summarize.py`, `analyze.py`, and `record_localization_bag.sh`.

| Question | Verified finding | Line references |
|---|---|---|
| **Frame of each recorded pose** | `gt_x/y/z` = `/ground_truth/pose` (`geometry_msgs/Pose`, no `frame_id` or stamp). `map_x/y` = TF lookup `map → base_footprint` using `rclpy.time.Time()` (latest available, **not** message timestamp). `odom_x/y` = `/odometry/filtered` (`odom → base_footprint` translation). `goal_x/y` = `/sblp/current_waypoint`, silently defaulting to `(0, 0)` before first waypoint arrives. `samples.jsonl` omits `frame_id`/`child_frame_id` and header timestamps. | `record.py:21-27,34-39,41-50` |
| **Simulation-time consistency** | **Inconsistent.** `record.py` sets `use_sim_time=True` and logs `sim_s = clock.now()` at a 0.5 s timer, sampling latest cached messages asynchronously. **However**, `summarize.py` slices the 300 s window and matches `05_sblp.log` `goal finished` timestamps using **wall time (`wall_s`)**, not `sim_s`. | `record.py:15,31,39,46`; `summarize.py:8,17-21` |
| **Raw wheel vs. filtered odometry** | **Conflated.** `record.py` records `/odometry/filtered` (the fuser's continuous `odom`-frame output, using wheel `vx` + IMU `omega_z` + IMU roll/pitch) into `odom_x/odom_y`. `summarize.py` labels this `"Raw odometry"` in plots and `raw_odom_error_*` JSON keys. `/terramechanic_odom` is **never recorded** by `record.py`. | `record.py:23,30,38`; `summarize.py:15,24-25` |
| **Error metric formulas** | `e = hypot(gt_x - map_x, gt_y - map_y)` (2D XY Euclidean error). `max = e.max()`, `rmse = sqrt(mean(e^2))`, `median = median(e)`, `final = e[-1]`. Formulas are mathematically sound, but depend on async 2 Hz sampling and the wall-time window slice. | `summarize.py:9-15`; `analyze.py:6-7` |
| **Physical waypoint arrival** | Matches `goal finished [...]` regex in `05_sblp.log` (wall timestamp `t`), selects the last CSV row with `wall_s <= t`, and reads `gt_goal_distance` + `map_goal_distance`. **Risk (suspected):** up to ≥0.5 s latency (`sample_age_s`), and if `/sblp/current_waypoint` already updated or hadn't arrived yet, `goal_x/y` can be paired with the wrong action result. | `summarize.py:17-21`; `record.py:38` |
| **Ground-truth isolation** | **Isolated (verified).** `grep -rn ground_truth src/` shows `/ground_truth/pose` is bridged only from `bot.urdf.xacro:823` / `gazebo_bridge.yaml:76` and subscribed only by `odom_visualizer_node.py:143,150` (and archived `odom_ground_truth_comparator.py`). Neither `ugv_trn`, `ugv_estimation`, `ugv_local_dem`, `ugv_obstacle`, `bot_navigation`, nor `sblp_planner` reads it. | `gazebo_bridge.yaml:76`; `odom_visualizer_node.py:143`; `terramechanic_localization.launch.py:363` |
| **Reproducibility from metadata** | **Insufficient.** `record.py` saves no git SHA, dirty diff, `ros2 param dump`, launch args, SBLP random seed, installed YAML checksums, or package versions, and overwrites hardcoded `/tmp/silent_sentry_trn/` paths. `summarize.py` overwrites hardcoded `docs/validation/20261022_trn/`. Random patrol seed defaults to `-1`, preventing controlled A/B comparison. | `record.py:18,28`; `summarize.py:6` |
| **Other recording bug** | `record.py` initializes `self.quality = 0.0` (instead of `None`/`NaN`), so initial samples before any `/trn/match_quality` message falsely record `0.0`. | `record.py:17` |

**Unverified assumption:** Whether `analyze.py:18` (`map_coordinates(ref, [y+150, x+450])`) aligns identically with `trn_core.cpp:246-253` (local uses `+(c+0.5)*res`, global uses `(gx - origin_x)/res` with no `-0.5` cell-center shift) has not been tested against a synthetic point-target DEM.

---

## 5. Paper / Documented Methodology vs. Implementation Discrepancies

> **Important scope note:** No standalone paper manuscript (`.tex`, `.pdf`, or `.docx`) exists in this workspace (the only PDF in the repo root is `frames_2026-09-19_11.54.55.pdf`). Comparison below is against documented methodology in `README.md`, `TUNING.md`, launch comments, `src/context/`, `antigravity_repository_status_and_audit_handoff.md`, and `docs/PROJECT_CONTEXT.md`. Claims inside an external manuscript must be verified against that draft separately.

| Topic | Documented / claimed | Actual implementation (verified) | Location |
|---|---|---|---|
| **Particle weighting** | `README.md:68,107-108` implies NCC MCL weighting; `odom_visualizer_node.py:508` labels the plot `"MAD likelihood"`; `trn_slam.yaml` (old installed copy) said `"MAD scoring"`. | Particles are weighted in log-space using **Gaussian offset-adjusted height residuals**: `log(w_new) = log(w_old) - 0.5 * (r / 0.6)^2`, NOT NCC and NOT MAD. Shifted NCC `(ncc+1)/2` is used **only** for `max_score` publication and the `min_peak_quality` (0.65) gate. | `trn_core.cpp:315,461,475-476`; `odom_visualizer_node.py:508` |
| **Terrain matching score & logging** | `README.md:298` reports `"MAD match quality (moving) 0.75–0.95"`; `trn_node.cpp:344` logs `"peak NCC=%.3f"`. | Published `/trn/match_quality` is shifted NCC `(ncc + 1) / 2 ∈ [0, 1]` (0.5 = uncorrelated). Idle ticks return NaN and are suppressed (`std::isfinite` check). | `trn_core.cpp:314-315`; `trn_node.cpp:337-345` |
| **Correction acceptance** | Simple quality/entropy gate described in `README.md:118` (`min_peak_quality 0.65`, `entropy_threshold 0.8`). | Multi-stage gate: motion spacing (`0.5 m` or `0.1 rad`), entropy (`>= 0.8`), flatness std, coverage (`>= 5%` else global recovery), `max_score >= 0.65 && smallest_residual <= 0.9` (may come from **different** particles), then posterior concentration (`correlations[best] >= 0.65 && residuals[best] <= 0.9 && mode_mass >= 0.55` within `3.0 m`, `0.25 rad` of weighted mean). Resampling runs **even when `unambiguous == false`**. | `trn_core.cpp:397-399,407-408,484-496,546-559,602-616` |
| **Factor graph inputs & covariance** | `terramechanic_localization.launch.py:19,237,252` comments state `fuser_node` subscribes to `/trn/match_quality` for covariance scaling. | `fuser_node` does **not** subscribe to `/trn/match_quality`; covariance enters only via `/trn/global_correction`, scaled by hardcoded `trn_cov_scale = 0.1` with roll/pitch variance overridden to `1e6`. `wheel_callback` ignores wheel `omega_z` and integrates `last_imu_omega_z_`. | `fuser_node.cpp:318-322,369,377-378` |
| **Frame ownership** | `README.md:88,92` says TRN owns `map→odom` and factor graph owns `odom→base_footprint`; `terramechanic_localization.launch.py:302` says `trn_node` publishes `map→odom`. | **`fuser_node` publishes both `map→odom` and `odom→base_footprint`** using `localization_frames(map_to_base, local_pure_odom)`. `trn_node` reads `map→odom` from TF and publishes `/trn/global_correction`. `odom_msg.pose.pose.position.z` stays `0.0` (from `local_pure_odom`). | `fuser_node.cpp:458-515`; `trn_node.cpp:299` |
| **Sensor & estimator update frequencies** | `README.md:65,68,88,295-296` claims 50 Hz fusion and 3 Hz TRN corrections. | Both `fuser_node` (`20 ms`) and `trn_node` (`333 ms`) use **`create_wall_timer`**, not sim-time timers, even when `use_sim_time:=true`. At RTF < 1.0, effective sim-time frequencies rise. Actual TRN input is gated by `dem_builder_node` (`publish_rate: 2.0` Hz) and motion spacing. Sensor URDF rates: LiDAR 10 Hz (`bot.urdf.xacro:443,556`), IMU 400 Hz (`:609`), GPS/etc. 1 Hz (`:664`). | `fuser_node.cpp:169`; `trn_node.cpp:154`; `terramechanic_localization.launch.py:182` |
| **Obstacle confidence freshness** | Implied dynamic confidence gating. | `ugv_obstacle` subscribes to `/trn/match_quality` and caches the last value indefinitely (`confidence_ = clamp(m->data, 0, 1)`), with no timestamp or staleness check across correction gaps. | `obstacle_node.cpp:81-85` |
| **Fuser diagnostics visibility** | Silent runtime errors would be visible. | `fuser_node.cpp:559-563` redirects `std::cerr` to `/dev/null` unless `SILENT_SENTRY_FUSER_DIAG` is set, hiding `[DIAG]` traces (while `RCLCPP_*` and raw `write()` crash handler remain active). | `fuser_node.cpp:554-563` |
| **Potential data race (suspected)** | Thread-safe publishing. | `fuser_node.cpp:480` reads `last_imu_omega_z_` outside `state_mtx_`. | `fuser_node.cpp:447-452,480` |
| **Physics engine** | Commit `55f2cfe` claims it restored `dartsim+ODE`; `PROJECT_CONTEXT.md` advises verifying SDF. | `thar_desert.sdf:5-18` specifies `<physics name="100Hz" type="bullet">` (`max_step_size=0.01`) and `world_only.launch.xml:15` sets `gz-physics7-bullet-featherstone-plugin`. Active world config **is Bullet-Featherstone**, matching `README.md:7,43`. | `thar_desert.sdf:5-18`; `world_only.launch.xml:15` |
| **Navigation architecture** | `README.md:63-68,265` describes `Smac / Hybrid-A* / RPP Controller`; `README.md:28` says `Namib Desert` vs. `Thar Desert` (`:43`). | Active `nav2_trn.launch.py` omits `planner_server` and runs `GoalToPath` + APF + Ackermann swept-arc avoidance. | `nav2_trn.launch.py`; `apf_controller.cpp`; `ackermann_avoidance.hpp` |
| **Experimental claims / fleet scope** | Three-sector fleet (`Alpha`, `Beta`, `Gamma`) and elastic geofencing. | Only single-robot `Alpha` running in central **Sector B** (`[-150, 150]^2`) has been recorded. Best completed Oct 22 run: 1/5 goals physically ≤ 2 m (108.31 m run). Follow-up: 0/1 goals physically ≤ 2 m (3.45 m physical vs. 2.00 m map). No revised-filter full run exists on disk. | `docs/validation/20261022_trn/` |

---

## 6. Test Results

No tests were modified.

### `colcon test` (`ugv_trn`, `ugv_estimation`, `ugv_local_dem`, `ugv_obstacle`, `bot_navigation`, `sblp_planner`)

| Package | Runner | Executed | Passed | Failed | Errors | Skipped | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `bot_navigation` | gtest (`test_ackermann_avoidance`, `test_apf_controller`) | 11 (3+8) | 11 | 0 | 0 | 0 | Clean pass. |
| `ugv_estimation` | gtest (`test_frame_geometry`) | 2 | 2 | 0 | 0 | 0 | Clean pass. |
| `ugv_local_dem` | gtest (`test_dem_builder_core`) | 3 | 3 | 0 | 0 | 0 | Clean pass. |
| `ugv_obstacle` | gtest (`test_obstacle_core`) | 6 | 6 | 0 | 0 | 0 | Clean pass. |
| `ugv_trn` | gtest (`test_trn_core`) | 7 | 7 | 0 | 0 | 0 | Clean pass. |
| `sblp_planner` | `colcon test` (`ament_python`) | 0 | 0 | **exit 5** | 0 | 0 | **`NO TESTS RAN`** — `colcon test` did not discover pytest tests. |

*(Note: `colcon test-result --all --verbose` reports `35 tests, 0 errors, 0 failures, 0 skipped`, which sums the 6 CTest wrapper entries plus 29 gtest cases.)*

### Direct `pytest` execution

| Target | Passed | Failed | Skipped | Warnings | Time |
|---|---:|---:|---:|---:|---|
| `src/2_ugv_fleet_brain/sblp_planner/test/` | **48** | 0 | 0 | 1 (GDAL 4.0 future exception warning) | 1.73 s |
| `src/2_ugv_fleet_brain/bot_navigation/test/test_ground_segmentation.py` | **6** | 0 | 0 | 0 | 0.16 s |

- **Total functional unit/integration tests verified passing directly:** **83 passed, 0 failed, 0 skipped** (29 C++ gtest + 54 Python pytest).
- **Not executed:** linter suites (`test_copyright.py`, `test_flake8.py`, `test_pep257.py` in `bot_navigation` and `ugv_ackermann_controller`) and interactive hardware script (`ugv_ackermann_controller/test_ps4_controller.py`).

---

## 7. Remaining Blockers Before Tuning or Paper Claims

1. **Missing full baseline run for revised TRN/fuser:** No complete patrol dataset exists after the `16:00`–`16:01` Oct 22 rebuilds; the revised persistent-filter run is unrecoverable.
2. **Non-reproducible recording/analysis tooling:** `record.py` and `summarize.py` overwrite hardcoded paths, mix wall-time and sim-time, conflate `/odometry/filtered` with raw wheel odometry, omit `/terramechanic_odom` and header timestamps/frame IDs, and save no run metadata (SHA, diff, param dump, seed).
3. **No standalone paper manuscript in repo:** Direct line-by-line verification against the paper's exact equations, tables, and wording requires the external manuscript.
4. **Silent `colcon test` blind spot:** `sblp_planner` exits code 5 (`NO TESTS RAN`) under `colcon test`, and `bot_navigation/test/test_ground_segmentation.py` is skipped by `colcon test` (`ament_cmake`).
5. **Runtime timing & observability gaps:** `create_wall_timer` in `trn_node.cpp:154` and `fuser_node.cpp:169` couples estimator rates to wall clock; `ugv_obstacle` retains stale `/trn/match_quality`; `fuser_node` redirects `std::cerr` to `/dev/null`; `trn_slam.yaml` parameter edits require rebuilding `ugv_localization` (copy install, not symlink).
6. **Unresolved localization physics/math issues (out of scope for Task 01):** rolling DEM vertical deformation from planar wheel `Z = 0`, provisional `terrain_residual_sigma_m = 0.6 m`, hardcoded `trn_cov_scale = 0.1`, ~4.45° initial yaw offset, and whether `global_dem` interpolation needs a `-0.5` cell-center shift.
7. **Single-robot scope only:** Multi-UGV sector execution (`Alpha`/`Beta`/`Gamma`) and elastic geofencing remain unvalidated end-to-end.

---

*Audit stopped here per Task 01 scope. No simulation launched and no algorithm tuning performed.*
