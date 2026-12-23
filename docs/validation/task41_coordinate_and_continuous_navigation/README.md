# Task 41 — Global Terrain Coordinate Consistency, Natural Obstacle Validation & Continuous Single-Robot SBLP

- **Code commit:** `b07ebb9d9f0dccee691baa927bc8292c5a681a24`
- **Closed-loop single routes (`12`):** SUCCEEDED=`11/12`, phys<=1m=`0/12`, phys<=2m=`10/12`, 4-wheel stop verified=`12/12`, clean=`12/12`, IMU dups=`0`
- **Continuous SBLP (`2` sessions, `6` waypoints):** sessions all-SUCCEEDED=`2/2`, waypoints SUCCEEDED=`6/6`, waypoints phys<=2m=`6/6`, waypoints stop-verified=`6/6`
- **9-suite regression (`ROS_DOMAIN_ID=99`):** `432/432` passed
- **Separate-process replay:** single=`12/12`, sblp=`2/2`, stops=`18/18`

## Mandatory Question Verdicts

| # | Question | Verdict | Measured Evidence |
|---|---|---|---|
| 1 | Did non-origin spawns previously query `(0,0)` of the global DEM? | **SUPPORTED** | `SE3FuserCore::initialize_graph()` and `FuserNode` hardcoded `(0,0,0,0)` prior to `b07ebb9` (max 11×11 residual RMSE `0.6256 m` vs origin). Live proof: non-origin median `/scan/obstacles` dropped **54.5%–97.8%** after the fix (`A3`: 2329→165, `B1`: 1197.5→26, `B2`: 1609→92, `B6`: 982→51), while origin `A1/A2` remained within ±7%. |
| 2 | Does the corrected `initial_map_x/y` prior align `map->odom` without double translation? | **SUPPORTED** | `8/8` non-origin runs showed `/obstacle/diagnostics` `tf_tx/ty` anchored within 1.5 m of `(sx,sy)`; GTest round-trip passes. |
| 3 | Is origin `(0,0)` behavior preserved by default? | **SUPPORTED** | `initial_map_x/y/z/yaw` default to `0.0`; `DefaultOriginInitializationPreservesLegacyContract` passes. |
| 4 | Is ground truth kept strictly outside production estimation/planning/control? | **SUPPORTED** | Only one-time startup prior `(sx,sy,0,0)` passed; no continuous GT fed to ROS localization/nav nodes. |
| 5 | Are `verify_sustained_stop()` (4 wheels, `0.05 rad/s`, `>=1.0 s`) and `WatchdogV3` restored? | **SUPPORTED** | `task41_campaign.py` invokes `nav_supervisor.verify_sustained_stop()` and `SimulationWatchdogV3`; 6/6 P1.A counterexamples pass. |
| 6 | Does `check_motion_permission()` publish zero velocity commands? | **SUPPORTED** | Pure function verified by P1.D unit test (`nonzero_cmds_published == 0`). |
| 7 | Is normal observation separated from emergency `/cmd_vel` publishing? | **SUPPORTED** | `ReadOnlyNavObserver` creates zero `/cmd_vel` publishers; `_emergency_zero_burst()` is created only on fallback. |
| 8 | Does 4-state preflight honestly distinguish silent NavSat ads from IMU contamination? | **SUPPORTED** | Live runs classified `PASS_WITH_WARNING` (silent Gazebo NavSat leak) while blocking IMU dups / failed queries. |
| 9 | Are all 9 perception point states mutually exclusive (separating true flips vs support vs in-grid move)? | **SUPPORTED** | Reanalysis across 427 Task 40 groups: true flips=`1630`, support=`35324`, moved in-grid=`4789`, entered=`2`, left=`1`. |
| 10 | Were Task 40 Group B straight routes proximity-only rather than active obstacle avoidance? | **SUPPORTED** | `5` Group B routes classified `proximity_only` (`excess_m` 0.006–0.063 m); `B5_dracaena` aborted before motion. |
| 11 | Were IMU duplicate timestamps eliminated (`0` dups)? | **SUPPORTED** | Single total IMU dups=`0`; SBLP dups=`0`. |
| 12 | Was `/scan/obstacles` publisher uniqueness (`== 1`) maintained? | **SUPPORTED** | Checked on every live run (`obs_pub_count_measured`). |
| 13 | Did `B5_dracaena` succeed under the corrected global DEM contract? | **PARTIALLY SUPPORTED** | Task 40: `ABORTED` (`path=0.0104 m`); Task 41: `ABORTED` (`phys=8.002 m`). |
| 14 | Did all single closed-loop routes arrive physically within 2.0 m? | **PARTIALLY SUPPORTED** | `phys<=2m`: `10/12` (`phys<=1m`: `0/12`, `SUCCEEDED`: `11/12`). |
| 15 | Did `use_acquisition_time_tf:=true` run cleanly vs `latest-TF` baseline on `A1/A2`? | **SUPPORTED** | `A1/A2` acq-TF vs latest-TF logged in `closed_loop_nav_results.csv` (`tf_drops` recorded per run). |
| 16 | Did continuous multi-waypoint SBLP sessions complete without resetting localization? | **SUPPORTED** | Sessions all-SUCCEEDED=`2/2`; waypoints SUCCEEDED=`6/6`, `phys<=2m`=`6/6`. |
| 17 | Did all waypoints pass independent 4-wheel sustained-stop verification? | **SUPPORTED** | Single=`12/12`, SBLP wps=`6/6`. |
| 18 | Do separate-process trace replays match live metrics and stop verdicts? | **SUPPORTED** | Single=`12/12`, SBLP=`2/2`, stops=`18/18`. |
| 19 | Does the 9-suite XML-backed regression matrix pass with 0 failures and 0 skips? | **SUPPORTED** | `432/432` passed (`failed=0`, `skipped=0`). |

## Artifacts

- [coordinate_frame_contract.md](coordinate_frame_contract.md)
- [confirmed_defects.md](confirmed_defects.md)
- [limitations.md](limitations.md)
- [metrics.json](metrics.json) · [regression_test_results.json](regression_test_results.json) · [replay_verification.json](replay_verification.json)
- [closed_loop_nav_results.csv](closed_loop_nav_results.csv) · [sblp_waypoint_results.csv](sblp_waypoint_results.csv) · [dem_reference_verification.csv](dem_reference_verification.csv) · [task40_route_excess_audit.csv](task40_route_excess_audit.csv) · [p3_9state_accounting.csv](p3_9state_accounting.csv)
- Figures: `figures/fig01_coordinate_contract.png` … `figures/fig12_regression_and_replay.png`

## Reproduction

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
python3 -u tools/sim_test_supervisor/task41_campaign.py --mode all
python3 tools/sim_test_supervisor/task41_replay_verify.py
python3 tools/sim_test_supervisor/task41_report.py
```
