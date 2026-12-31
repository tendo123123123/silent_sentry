# Task 50 — Persistent Navigation Failure Recovery, Geofence Enforcement and Three-Robot Fleet Reliability

- **Baseline:** `a1afd566fc0728ca2951ad753a4957b2b7ebc16a` (Task 49 M3)
- **Milestone 1:** `3bbd0cc4179b42c67fe5777778b629ab1277659e` (independent T49 audit, failure reconstruction, coverage v2, Replay v9, H1–H10 tests)
- **Milestone 2:** `1d19ddea6c46a1487cb469528143ad22ef03ca6c` (bounded SBLP recovery, APF live geofence gate + curved reverse, watchdog fix, `T1–T5`, `F1/F4`)
- **Milestone 3:** this commit (full-duration `Group C` `3×600 s`, `Group D1` `1,200 s`, `Groups A/B/E`, `22/22` live Replay v9, `572/572` regressions, `31` CSVs, `6` JSONs, `8` MDs, `30` PNGs)
- **Frozen config:** `localization_profile:=task24`, `zero_delta_debounce_s:=0.10`, `enable_clear_turn_speed:=true`, SBLP `l_min=8.0, l_max=80.0, levy_beta=1.8, terrain_cost_threshold=0.8`, `2.0 m` goal tolerance, max fleet size `3` (`alpha`, `beta`, `gamma`).

## Headline Results (Task 49 → Task 50)

| Metric | Task 49 | Task 50 |
|---|---|---|
| Live Replay verification | `0 / 10` (`v8`) | **`22 / 22` (`100%`, `v9`)** |
| Verified stops (4 wheels + chassis) | `18 / 20` | **`38 / 38` (`100%`)** |
| Unresolved actions | `1` (`E_gamma_restored_w001`) | **`0`** |
| Regression suite (9 suites, `ROS_DOMAIN_ID=99`) | `527 / 527` | **`572 / 572` (`100%`)** |
| Exact TF in `C1–C3` (Alpha / Beta / Gamma) | `100.0% / 0.97% / 0.71%` (C+D) | **`99.9% / 98.0% / 97.6%`** |
| Exact TF in `D1` (Alpha / Beta / Gamma) | `100.0% / 0.7% / 0.6%` | **`99.8% / 99.6% / 99.5%`** |
| Group B matched `240 s` (`SUC / AB / ≤2 m`) | `13 / 11 / 8` | **`12 / 0 / 9`** |
| Group C matched `360 s` (`SUC / AB / ≤2 m`) | `35 / 85 / 18` | **`37 / 10 / 22`** |
| Group C full `600 s` (`SUC / AB / ≤2 m`) | *(not run)* | **`48 / 10 / 28`** |
| Group D matched `600 s` (`SUC / AB / ≤2 m`) | `25 / 64 / 19` | **`21 / 6 / 14`** |
| Group D full `1,200 s` (`SUC / AB / ≤2 m` / cov) | *(not run)* | **`29 / 6 / 19` / `3.373%`** |
| `F1` Beta B2 A/B (`120 s` aborts) | `19` (baseline loop) | **`5` (bounded → `SAFE_HOLD`)** |
| Movement-induced geofence crossings | `6` (max `-10.514 m`, `230.87 robot-s`) | **`5` (max `-1.466 m`, `-86.1%` peak)** |
| `E5/E6` micro-burst schema & `E3` clock | schema wrong / clock frozen | **exact `polygon` schema / `verified_interruption=true`** |

## Answers to All 35 Mandatory Questions

1. **All external Task 49 findings independently verified?** `SUPPORTED` — All 28 (`P0.1–P0.28`) reproduced in `task49_independent_audit.csv`.
2. **Why did Beta experience 121 aborts?** `SUPPORTED` — Natural tree/slope cluster (`15_-_Default` @ `0.10 m`, `14_-_Bark` @ `0.67 m`, `slope=12.97°`, `pgm_min=0`) caused `449–565` obstacle returns and `APF: no clear forward or permitted reverse arc`.
3. **Were all three Beta failure regions physically equivalent?** `SUPPORTED` — LSQ terminal centers `(106.401,-36.529)`, `(106.896,-36.442)`, `(106.099,-36.853)` lie within `0.8972 m` max pairwise separation (exact match to raw GT, `max_res <= 0.0004 m`).
4. **What caused Gamma's 39 aborts?** `SUPPORTED` — `w003` crept into a `wild_rooibos_bush` shrub at `(-6.287, 84.160)` (`min_obs_dist = 0.634 m`), followed by 38 repeated `APF: no clear forward or permitted reverse arc` aborts.
5. **What produced the ~4.17 s failure cycle?** `SUPPORTED` — `ackermann_to_bt.xml` `RecoveryNode(1)` runs `Wait(3.0 s)` between two `FollowPath` failures (`failure_tolerance = 0.5 s` each), totaling `~4.17 s` median (`155/160 < 5 s`).
6. **Were natural obstacles directly implicated?** `PARTIALLY SUPPORTED` — GLB vertex proximity (`0.10–0.68 m`), DEM slope, and LiDAR returns are confirmed; material-specific physical contact cannot be attributed from combined `terrain_with_vegetation_collision`.
7. **Was physical immobilization independently observed?** `PARTIALLY SUPPORTED` — `B2/β` (`cum=0.250 m / 55.28 s`), `D1/β` (`cum=0.326 m / 320.16 s`), and `C1/γ` (`0.026 m / 60 s`) exhibited near-zero motion; `C2/β` moved `7.006 m` before trapping.
8. **Did production SBLP keep dispatching without progress?** `SUPPORTED` — `sblp_goal_generator.py::_result_cb` cleared `self.busy` unconditionally after `ABORTED`.
9. **How is persistent navigation failure now detected?** `SUPPORTED` — `SBLPSessionManager` tracks `consecutive_aborts` and `local_cluster_aborts` within `2.0 m` radius (`max_consecutive_aborts = 3`).
10. **How many recovery attempts succeeded?** `SUPPORTED` — `0` live recoveries succeeded in trapped natural clusters (`F1`, `C2/β`, `C2/γ`, `D1/β`), while unit tests verify the full `RECOVERY_SUCCEEDED` path; bounded recovery prevented infinite loops in every live trap.
11. **How many failures resulted in verified safe holds?** `SUPPORTED` — `4` live candidate sessions entered verified `SAFE_HOLD` (`F1_candidate`, `C2/β`, `C2/γ`, `D1/β`) with `stop_verified=True`.
12. **Were any recovery actions counted as stochastic successes?** `SUPPORTED` (none were) — `goal_kind='recovery'` is strictly separated from `goal_kind='stochastic'`.
13. **Were historical watchdog triggers valid?** `PARTIALLY SUPPORTED` — `2/6` (`A2/α`, `C2/α`) were `TRUE_POSITIVE` stalls; `4/6` were `FALSE_POSITIVE` short-window reversal triggers.
14. **Are watchdog decisions now actively enforced?** `SUPPORTED` — Enforced live on `C1/γ`, `C2/α`, and `C3/α` while healthy peers continued independently.
15. **Why did six historical geofence crossings occur?** `SUPPORTED` — `APFController` had zero polygon awareness; reactive avoidance swung past boundaries (`C3/γ` goal only `1.08 m` inside `X=-30`).
16. **Were all corrected executed footprints contained?** `NOT SUPPORTED` — `20/22` sessions had `0` physical crossings; `C3/γ` (`-1.466 m`, `-86.1%` vs T49) and `D1/γ` (`-0.756 m`) crossed due to localization drift exceeding the `0.6 m` estimated-pose margin.
17. **Are dynamic updates and invalid polygon rollback verified?** `SUPPORTED` — Both live (`E5` Alpha `0→1`, peers `0`; `E6` `"polygon must have at least 3 vertices"` rollback) and `H1–H10` unit tests.
18. **What caused Beta and Gamma transform asymmetry?** `SUPPORTED` — `T4` vs `T5` proved the `100%` exact-TF robot strictly followed `creation_order[0]`, compounded by Task 49's `1.8 wall s` (`~1.19 sim s`) wait cutoff.
19. **What exact-transform coverage was achieved?** `SUPPORTED` — `T1–T3` solo: `100.0%`; `C1–C3`: `99.9% / 98.0% / 97.6%`; `D1`: `99.8% / 99.6% / 99.5%`.
20. **How many actions physically arrived within 1 m and 2 m?** `SUPPORTED` — `16` within `1.0 m`, `71` within `2.0 m` (`108 SUCCEEDED` total across 22 sessions).
21. **Did physical arrival accuracy improve over Task 49?** `PARTIALLY SUPPORTED` — Matched `B` (`8→9`) and `C` (`18→22`) improved; `D` matched `600 s` had fewer total attempts (`14` vs `19`) because `beta` entered `SAFE_HOLD` instead of looping `64` times.
22. **Did navigation productivity improve?** `SUPPORTED` — `C` matched `360 s` succeeded rose `35→37` while aborts fell `85→10` (`-88.2%`); `B` matched `240 s` achieved `12 SUCCEEDED / 0 ABORTED`.
23. **What was the longest consecutive abort sequence?** `SUPPORTED` — Candidate runs: **`5`** (`3` stochastic + `2` recovery → `SAFE_HOLD`), vs **`64`** in Task 49 and **`19`** in Task 50 `F1_baseline`.
24. **How much time was spent without useful progress?** `SUPPORTED` — Trapped loop time dropped from `~633.6 s` (Beta) + `~191.2 s` (Gamma) in Task 49 to `~21–25 s` per trap before bounded `SAFE_HOLD`.
25. **What physical footprint coverage was achieved?** `SUPPORTED` — `D1` (`1,200 s`, `1.0 m` grid): `581.0 m²` (`3.373%`, `3.0 m²` out-of-region); `C1` (`600 s`): `2.914%`.
26. **What sensor-observed coverage was independently measured?** `INCONCLUSIVE` — Raw 3D clouds were not archived; proximity disks are never substituted (`sensor_observation_coverage.csv`).
27. **How sensitive are coverage values to grid resolution?** `SUPPORTED` — `D1`: `1.00 m → 581.0 m² (3.373%)`, `0.50 m → 564.0 m² (3.274%)`, `0.25 m → 566.25 m² (3.287%)` (`~3%` spread).
28. **Did all three robots operate asynchronously throughout D1?** `SUPPORTED` — Independent seeds `(7, 777, 31415)`, distinct action counts `(12, 8, 19)`, `beta` entered `SAFE_HOLD` while `alpha` and `gamma` continued to `1,200.0 s`.
29. **Was Gamma telemetry interruption and recovery verified?** `SUPPORTED` — `E3` clock advanced continuously (`84869.7 → 84870.6 s`), `received_after_exit=0`, `stale_detected=true`, `verified_interruption=true`; `E4` restored cleanly (`imu_pubs={1,1,1}`, `cmd_pubs={1,1,1}`).
30. **Were all final stops independently verified?** `SUPPORTED` — `38/38` (`100%`) verified (4 wheels + chassis).
31. **Did every completed experiment pass actual live replay?** `SUPPORTED` — `22/22` (`100%`) separate-process Replay v9 `ok=true, errors=[]`.
32. **Did any session terminate with an unresolved action?** `SUPPORTED` (zero) — `unresolved = 0` across all `198` dispatched actions.
33. **What is the sustained three-robot RTF?** `SUPPORTED` — `0.6353` (`D1`, `1,200 s`), `0.6364–0.6508` (`C1–C3`, `600 s`).
34. **What engineering limitations remain?** `SUPPORTED` — Localization drift > `0.6 m` near edges (`C3/γ`, `D1/γ`), lethal vegetation traps requiring global bypass planning, unarchived raw point clouds, Gazebo NavSat leak (`+1`/spawn), host RTF `~0.64`. See `limitations.md`.
35. **Is the fleet ready for autonomous region allocation and coordinated coverage management?** `PARTIALLY SUPPORTED` — Supervision, bounded failure containment, async multi-robot lifecycle, TF measurement, and Replay v9 are now solid; residual localization drift near boundaries and lethal-grove bypass planning should be addressed before dynamic cooperative reallocation.

## Reproduction

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
python3 -u tools/sim_test_supervisor/task50_fleet_runner.py --mode tf_controls --sim-s 45
python3 -u tools/sim_test_supervisor/task50_fleet_runner.py --mode group_f --sim-s 120
python3 -u tools/sim_test_supervisor/task50_fleet_runner.py --mode group_e
python3 -u tools/sim_test_supervisor/task50_fleet_runner.py --mode group_a --sim-s 180
python3 -u tools/sim_test_supervisor/task50_fleet_runner.py --mode group_b --sim-s 240
python3 -u tools/sim_test_supervisor/task50_fleet_runner.py --mode group_c --sim-s 600
python3 -u tools/sim_test_supervisor/task50_fleet_runner.py --mode group_d --sim-s 1200
python3 -u tools/sim_test_supervisor/task50_report.py
```
