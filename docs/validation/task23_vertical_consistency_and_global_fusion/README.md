# Task 23 — Vertical Reference Consistency, Independent Terrain Contribution, Temporal Dependence & Closed-Loop Gazebo Readiness

**Starting HEAD:** `d5f92ef7ebffe49551994c25c7b4cd7810396045`
**Environment:** ROS 2 Jazzy · Gazebo Harmonic · Bullet-Featherstone (100 Hz) · `thar_desert` · `alpha` · headless
**Unique tests:** **`224 / 224` passed** (`64` unique C++ GTests + `160` unique pytest; `7` CTest wrappers excluded; `+8` over Task 22's **true unique** `216`). Zero failures, errors, or skipped (`ROS_DOMAIN_ID=99`).

## Key Results Summary

### 1. Live Task 23 Gazebo Runs (`localization_profile:=task23`, `use_trn_z_prior:=false`, `5/5` `verified_stopped`, `bad: {}`)
| Run | Status | Sim (s) | Path / Disp (m) | Map World RMSE (m) | Filt SE(2) (m) | vs Filt | Pub Acc / Graph TRN | QRes / Amb |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `T23_stat_level_60s` | `completed` | 60.03 | 0.0 / 0.0 | 0.1505 | 0.0000 | — | 0 / 0 | 0 / 0 |
| `T23_dev_ext_nw_480s` | **`completed`** | 480.03 | 149.24 / 65.13 | **`1.0373`** | 2.7751 | **`-62.6%`** | 210 / 210 | 26 / 25 |
| `T23_unseen_nw_fig8_480s` | `oscillating_no_progress` | 139.20 | 50.78 / 35.61 | **`1.1650`** | 2.1638 | **`-46.2%`** | 86 / 86 | 0 / 0 |
| `T23_unseen_nw_long_540s` | `oscillating_no_progress` | 330.68 | 108.14 / 35.66 | **`1.0620`** | 1.8672 | **`-43.1%`** | 128 / 128 | 0 / 46 |
| `T23_unseen_w_arc_420s` | `immobilized` | 57.23 | 15.74 / 15.72 | 0.6852 | 0.4569 | +50.0% | 27 / 27 | 0 / 0 |

### 2. True Task 22 Paired Replay (`fuser_replay_cli`, 9 streams × 6 variants, `3×` SHA-256 identical `86ddecab305cb3a5`)
- **TRN ON (`D_t22_xyz_yaw`) beats TRN OFF (`C_trn_off_common_kf`) on `8/9` moving Task 22 streams:** `-50.9%` (`ho_ne`), `-53.5%` (`ho_n2`), `-8.2%` (`fresh_sw`), `-74.1%` (`ext_nw`), `-74.6%` (`rep_ext_nw`), `-55.7%` (`unseen_n_arc`), `-77.4%` (`unseen_ne_long`), `-58.7%` (`unseen_nw_serp`); only low-relief `E_mixed` favors OFF (`0.388` vs `0.584 m`).
- **Vertical factor trade-off:** `F_xy_yaw_noz` (`use_trn_z=0`) beats `D_t22_xyz_yaw` on `rep_ext_nw` (`1.073` vs `1.091 m`) and live `T23_dev_ext_nw_480s` (`1.0373 m`), but on steep `ho_n2` relaxing Z without a true vertical anchor allows Z drift (`0.61 → 1.52 m`) and raises XY RMSE (`1.363 → 1.609 m`).

### 3. Closed-Loop Gazebo Nav2 + TRN (`localization_profile:=task23`) Smoke Test
- **Goal `(6.0, 6.0)`:** **`succeeded`** in `22.53 s`, `7.60 m` displacement, **`0.8207 m` physical goal error** (`1.9604 m` estimated), `0.0 rad/s` final wheel velocity, **`0` TF multi-parent conflicts**.
- Integration catch: `/cmd_vel` has two advertisers (`["/behavior_server", "/velocity_smoother"]`) because `behavior_server` is not remapped to `cmd_vel_nav` in `nav2_trn.launch.py`.

## Answers to the 22 Final Questions

1. **Were all Task 22 results reproduced independently?** **SUPPORTED** — All 11 valid runs & 7 excluded runs verified directly from raw JSONL/XML/NPZ; Findings A–I & K `CONFIRMED`, Finding J confirmed `fig11`==`fig12` (both plotted snapshot `idx=81`, uphill reverse).
2. **Is the current published TRN Z physically correct?** **NOT SUPPORTED** — `trn_node.cpp:351` hardcodes `odom_prior.z()=0.0`, so `TRNCore` emits `median(G-L)` rather than robot elevation.
3. **Does it represent robot elevation or vertical map registration?** **Vertical map registration** (`mean_z_offset`), proven on `ho_n2` (`GT` spans `3.388 m`; published TRN Z stays `[+0.040, +0.268] m`).
4. **Why did local-Z and GT-Z residuals differ by 3.8 mm while mean biases differed by 49.53 cm?** **SUPPORTED** — Two additive offsets: a `+1.063 m` `set_pose` teleport (`i=1→2`, `vx=0`) plus `-0.5676 m` post-teleport wheel-slip over-travel (`vx·dt·sin(p)` vs `ds_3d·sin(p)`), summing to `~+0.454 m`; median-shifting inside `trim80` cancels per-patch offset.
5. **Does correcting or excluding the Z observation improve horizontal localization and graph consistency?** **PARTIALLY SUPPORTED** — Improves `ext_nw` live (`1.0373` vs `1.0885–1.1188 m`) and replay `rep_ext_nw` (`1.073` vs `1.091 m`), but worsens steep `ho_n2` (`XY 1.363→1.609 m`, `Z 0.61→1.52 m`) due to unanchored IMU Z drift.
6. **Is the production DEM equivalent to the Task 22 offline Python reconstruction?** **PARTIALLY SUPPORTED** — Trends match (`A`: `0.4885` vs `0.4810 m`; `B`: `0.2409` vs `0.2399 m`; `F max=20`: `0.1278` vs `0.1344 m`), but production `max_chunks=200` gives `0.1530 m` (vs Python `max_k=20` `0.1344 m`) and uses real odometry/IMU rather than GT poses/yaw/distance/`z0`.
7. **Which configuration change caused the `E_mixed` regression?** **PARTIALLY SUPPORTED** — Paired replay isolates `E_mixed` TRN ON (`0.584 m`) vs common-KF OFF (`0.388 m`) and native OFF (`0.474 m`), showing low-relief TRN observations themselves shifted RMSE upward under the `d=10 m` + `local_elev` DEM.
8. **How much terrain contribution is demonstrated using identical Task 22 sensor streams?** **SUPPORTED** — TRN ON cuts RMSE **`-8.2%` to `-77.4%`** on **`8/9`** moving Task 22 streams (exact common-KF C++ replay, `3×` SHA-256 identical).
9. **How much improvement results from heading initialization vs subsequent drift correction?** **SUPPORTED** — Startup `-4.09° to -4.44°` yaw error implies up to **`6.79 m`** lateral error over `88 m` displacement; TRN corrects heading online (`map_abs_yaw_rmse 2.1–2.6°` on extended routes) and holds world RMSE at `1.04–1.19 m`.
10. **Why does map localization improve world accuracy while losing short-distance RPE?** **SUPPORTED** — Global TRN corrections remove cumulative heading/position drift (improving world RMSE `-37% to -68%`), while discrete `map→odom` adjustments degrade 5 m / 10 m relative smoothness (`0/9` beat `filt_se2`).
11. **How much actual sensor evidence is shared between incorporated terrain observations?** **SUPPORTED** — `weighted_hist_frac = 97.4–97.5%`, `mean_uniq_scans = 182–199` (capped at `200`, `0` 256-bit overflows), consecutive `20×20` ROI IoU high across dense updates.
12. **Is repeated information contributing to excessive confidence?** **SUPPORTED** — Signed observation error lag-1 autocorrelation is **`0.94–0.997`** (`N_eff ≈ 0.4–4.8` out of `86–212` accepted events on wide routes).
13. **Is particle posterior covariance consistent with measured errors?** **NOT SUPPORTED** — Empirical 2D χ²₂ 95% coverage is **`57–83%`** on wide routes (mild overconfidence).
14. **Is the optimized graph-state covariance independently valid?** **INCONCLUSIVE** — Not yet calibrated with correlation-aware effective sample weighting.
15. **What proportion of terrain observations genuinely improve localization in controlled replay?** **PARTIALLY SUPPORTED** — In single-event counterfactuals (`n=20`), post-outage re-acquisition (`fresh_sw#17`) saves **`-0.563 m`**, while dense interior events change global RMSE by `<0.0004 m` (heavy redundancy).
16. **Which output policy best balances average error and severe outliers?** **Weighted Mean** (or Mode Centroid) — MAP cuts RMSE by only `4.6 cm` (`1.0003→0.9545 m`) while **`2.3×` worsening `≥2.0 m` outliers** (`12→28`) and max error (`2.46→3.99 m`).
17. **Can the rover retain reliable local motion during prolonged terrain unavailability?** **SUPPORTED** — `fresh_sw` ran through a **`121.2 s / 37.52 m`** outage with continuous jump-free `odom→base_footprint` and zero solver failures.
18. **What explains the remaining `fresh_sw` performance gap?** **SUPPORTED** — 1D ridge ambiguity (`93` ambiguity rejections, `0` `qres`), yielding only `18` accepted updates.
19. **Does the normal user launch reproduce the validated configuration?** **Previously NOT SUPPORTED; FIXED** — Added versioned `localization_profile` (`legacy_t21`, `task22`, `task23`), verified by `test_launch_profiles.py` (`3/3`) and live `ros2 param dump`.
20. **Does closed-loop Gazebo navigation work with the corrected localization stack?** **PARTIALLY SUPPORTED** — Smoke test `succeeded` in `22.53 s` (`0.8207 m` physical error, `0.0 rad/s` stop, `0` TF conflicts), with dual `/cmd_vel` publisher warning (`/behavior_server` + `/velocity_smoother`).
21. **Does the frozen candidate improve genuinely unseen routes (completed vs partial)?** **PARTIALLY SUPPORTED** — Completed `T23_dev_ext_nw_480s` hit **`1.0373 m`** (`-62.6%` vs `filt_se2`); partial unseen runs beat `filt_se2` on `2/3` (`-46.2%`, `-43.1%`), with early snag halts (`57 s`, `139 s`, `331 s`).
22. **Which limitations remain before the project is operationally complete in simulation?** True map-frame vertical anchor, correlation-aware covariance, `behavior_server` `cmd_vel` remap, multi-world trials, passive-wheel slope braking, ridge-ambiguity mitigation, and fixed-lag iSAM2 smoothing.

## Recommended Launch Commands
- **Task 22 (current recommended default with weak Z pinning):**
  `ros2 launch ugv_localization terramechanic_localization.launch.py bot_name:=alpha use_sim_time:=true localization_profile:=task22`
- **Task 23 experimental (relaxes invalid TRN Z prior):**
  `ros2 launch ugv_localization terramechanic_localization.launch.py bot_name:=alpha use_sim_time:=true localization_profile:=task23`
- **Reproduce offline report:** `python3 tools/sim_test_supervisor/task23_report.py`
- Raw logs (`runs/`, `_replays/`, `_dem_replay/`, `nav_smoke/`) remain local and excluded from Git.
