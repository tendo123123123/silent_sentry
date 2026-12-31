# Task 25 — Integrated Navigation Validation, Session Termination & Experimental Integrity

**Code commit:** `218c5c97c7e805b29a97322d749731aa6ea2fb0f` · **Starting HEAD:** `46c925581250a73295f8f8d4a48f330f2f3efc99`
**Environment:** ROS 2 Jazzy · Gazebo Harmonic · Bullet-Featherstone (100 Hz) · `thar_desert` (persistent headless) · `alpha` · `localization_profile:=task24` · live controller verified **`bot_navigation::APFController`** (`max_linear_vel = 0.5 m/s`, `xy_goal_tolerance = 2.0 m`)
**Unique regression tests (`ROS_DOMAIN_ID=99`):** **`247 / 247` passed** (`65` unique C++ GTests + `182` unique pytest; `7` CTest wrappers excluded; `0` failed, `0` errors, `0` skipped; `+17` vs Task 24).

---

## Executive Results

### 1. Independent Task 24 Audit (`12 / 12` Confirmed — `task24_independent_audit.csv`)
- All 12 external-review findings independently reproduced from committed source, raw `04_sblp.log`, `cmd_vel.jsonl`, and production functions:
  - Only `3/6` Task 24 SBLP waypoints were inside `120 s` (2nd WPs: `120.84, 120.38, 120.16 s`).
  - Zero Task 24 SBLP waypoints finished `[SUCCEEDED]` (all 3 first WPs finished `[CANCELED]`; all 3 post-deadline second WPs had `UNKNOWN` terminal status).
  - Two first WPs were `80 m` (`160 s > 120 s` straight-line minimum at `0.5 m/s`).
  - Original `check_command_authority()` hid duplicate endpoints sharing a node name via `set()`.
  - Original `verify_sustained_stop()` falsely accepted sparse (`t=0,3`) and disjoint (`w:0..1.1, c:2..3.1`) telemetry.
  - Task 24 vertical ablation is **`XY=7/9, Z=7/9`** (not hardcoded `8/9` in Task 24 `fig15`); XY regressions are `T22_dev_E_mixed_600s` and `T22_rep_ext_nw_480s`.
  - Task 24 sensor-only DEM check compared **1** final pair (scan `179`) out of `180` scans / `36` live DEMs.
  - Task 24 `first_move_s` on sequential `B1`/`B2` was session-relative; `cmd_zero_t` was stop-check start time, not actual observed zero `/cmd_vel`.
  - Outdated `RPP` comments removed from `nav2_trn.launch.py` and `nav2_params.yaml`.

### 2. Explicit Session Termination & Hardened Stop Verifier (`218c5c9`)
- Added `SBLPSessionManager` (`sblp_session.py` + `sblp_goal_generator.py`): `/sblp/terminate_session` (idempotent), `/sblp/cancel_goal` (keeps session `ACTIVE`), `/sblp/session_state`, `/sblp/event` (stable `wp_id` + `action_uuid`), late-callback safety.
- Hardened `nav_supervisor.py`: endpoint-GID `/cmd_vel` authority (no `set()` deduplication), strict simultaneous overlapping final stationary window (`>= 1.0 s`, gap-bounded, finite, monotonic, fresh, all 4 actual URDF wheel joints `base_{front,back}_{left,right}_wheel_joint`), 7 separated timestamps, and never overwriting a failed `normal_stop` with `fallback_stop`.
- Preserved 3 earlier diagnostic Group C runs under local `runs/diag_wrong_wheel_name_C*` (caught wheel-joint-name mismatch immediately).

### 3. Live Gazebo Campaign (19 Valid Sessions, `thar_desert` Preserved)
| Group | Outcome | Command Authority | Normal Stop Verified |
|---|---|---|---|
| **A (Direct Nav2, `A1–A6`)** | `5/5` `SUCCEEDED`, `1/1` `CANCELED` (`10.0 s`) | `6/6` `0` violations | **`6/6`** (`3.60–3.83 s`, `fb=False`) |
| **B (Seq 3-Goal, `B1–B2`)** | **`6/6` `SUCCEEDED`** (goal-rel `first_move = 0.21–0.34 s`) | `2/2` `0` violations | **`2/2`** (`3.66–3.70 s`, `fb=False`) |
| **C (SBLP Termination, `120 s`)** | **`3/3` `TERMINATED`, `0` post-term dispatches** | `2/3` `0` violations (`C3`: `6` fb polls) | `2/3` (`C3`: `wheel_not_sustained`, `0.84 s`) |
| **D (SBLP Completion, 5 seeds)** | **`4/5` `SUCCEEDED`, `1/5` `CANCELED`** (`0` post-term) | `3/5` `0` violations (`D3,D5`: `6` fb polls) | `3/5` (`D3: 0.61 s`, `D5: 0.79 s`) |
| **E (Obstacle Safety, `E0–E2`)** | `E0: SUCCEEDED`, `E1: ABORTED`, `E2: SUCCEEDED` | `E0,E2: 0`, `E1: 6` fb polls | `E0,E2: True`, `E1: False (0.90 s)` |

- **Combined A+B non-cancel goals:** **`11 / 11` `SUCCEEDED` (`100%`)**, **`11 / 11` ≤ `2.0 m` physical** (`0.6847–1.8984 m`, mean `1.2408 m`), **`5 / 11` ≤ `1.0 m`**.
- **Group D SBLP completion (`max_waypoints=1`, ample predeclared budgets):**
  - `D1_comp_seed42` (`80.0 m`): **`SUCCEEDED`** (`193.5 s / 320 s`, `normal_stop=True` `3.65 s`, `auth_v=0`).
  - `D2_comp_seed101` (`15.8 m` behind): **`SUCCEEDED`** (`138.7 s / 240 s`, `normal_stop=True` `3.74 s`, `auth_v=0`).
  - `D3_comp_seed2026` (`80.0 m` behind): **`CANCELED`** at `360 s` budget (`remaining_m=0.0`, `map_dist_m=6.53 m` — overshot target laterally, honest bug discovery!).
  - `D4_comp_seed7` (`32.7 m`): **`SUCCEEDED`** (`68.2 s / 260 s`, `normal_stop=True` `3.64 s`, `auth_v=0`).
  - `D5_comp_seed777` (`31.2 m`): **`SUCCEEDED`** (`72.4 s / 260 s`, `normal_stop=False` `0.79 s`, wheel twitch while `chassis_sustained=3.98 s`).
- **Group E obstacle safety (independent GT vs AABB, circumscribed `r = 0.806 m`):**
  - `E1_box_inline` (`1.2×1.2×1.6 m` box at `5,0`): avoided with **`+0.1305 m` surface clearance** (`potential_collision=False`, `wz_flips=0`), then `ABORTED` at `(7.07, 2.69)`.
  - `E2_wall_blocked` (`0.8×6.0×1.8 m` wall at `4.5,0`): steered around and `SUCCEEDED` (`51.92 s`, `12.69 m` path, `phys_err=1.8961 m`), with tight **`0.6056 m` center-to-wall clearance** (`-0.2006 m` vs circumscribed `0.806 m`, flagged honestly as `potential_collision=True`).

### 4. Full-Sequence Sensor-Only `LocalDEM` Equivalence (`0` GT!)
- **`36 / 36` live DEM grids matched** (`176` scans, `176` replay grids, **`0` unmatched**, `max_stamp_sep = 0.12 s`):
  - **`mask_iou_min = 0.9950`**, **`mask_iou_mean = 0.9997`**, **`MAE = 0.00064 m`**, **`RMSE = 0.00075 m`**, **`max_abs_diff = 0.01507 m`** (startup scans; `< 1 mm` steady state).

---

## Answers to the 16 Final Questions

1. **Did Task 24 SBLP demonstrate completed autonomous waypoints?** **NOT SUPPORTED** — `0/3` in-window waypoints succeeded (all 3 finished `[CANCELED]`; 3 post-deadline waypoints were `UNKNOWN`).
2. **How many Task 24 waypoints were generated inside the 120 s window?** **`3`** (`6` total; `3` post-deadline at `120.84, 120.38, 120.16 s`).
3. **Was single command authority maintained throughout Task 24 shutdown?** **NOT SUPPORTED** — all `3/3` Task 24 SBLP runs created a competing supervisory `/cmd_vel` publisher without polling authority during stop checks.
4. **Can the original stop verifier falsely accept sparse or non-overlapping telemetry?** **SUPPORTED** — both `case_7a` (`t=0,3`) and `case_7b` (`w:0..1.1, c:2..3.1`) returned `verified_stopped=True`.
5. **Does the corrected verifier reject these cases?** **SUPPORTED** — `11/11` tests in `test_task25_supervisor.py` pass; rejects sparse, disjoint, stale, missing-wheel, NaN, timestamp-reversal, and brief-stop-then-move cases.
6. **Does session termination prevent all post-termination waypoint dispatches?** **SUPPORTED** — **`8 / 8`** Task 25 SBLP sessions (`C1–C3`, `D1–D5`) achieved `final_session_state=TERMINATED` and **`post_term_dispatch_count = 0`**.
7. **Does normal termination succeed without a competing velocity publisher?** **PARTIALLY SUPPORTED** — succeeded with `0` violations and `fb=False` in **`8/8`** A+B, **`2/3`** C (`C1,C2`), **`3/5`** D (`D1,D2,D4`), and **`2/3`** E (`E0,E2`). Remaining `4` runs (`C3,D3,D5,E1`) had brief wheel twitches (`0.61–0.90 s` vs `1.0 s` required) while `chassis_sustained=3.98 s` — triggering separate `fallback_stop`.
8. **Do direct and sequential navigation results remain repeatable?** **SUPPORTED** — Task 24 (`11/11` succeeded, mean `1.1969 m`) and Task 25 (`11/11` succeeded, mean `1.2408 m`, `8/8` normal stops verified).
9. **What percentage of successful A+B actions finish within 1 m and 2 m physical?** **`45.5%` (`5/11`) ≤ 1.0 m** and **`100.0%` (`11/11`) ≤ 2.0 m** (`0.6847–1.8984 m`).
10. **How many autonomous SBLP goals were dispatched, accepted, and succeeded?** Group C (`120 s` termination test): `3` dispatched, `3` accepted, `0` succeeded (`3` `CANCELED`). Group D (completion budgets): `5` dispatched, `5` accepted, **`4` succeeded (`80%`)**.
11. **How many were censored, canceled, rejected, aborted, or timed out?** Group C: `3` `CANCELED` (`0` rejected/aborted). Group D: `1` `CANCELED` (`D3` at `360 s` budget, `0` rejected/aborted).
12. **Is obstacle avoidance demonstrated by independent clearance & collision checks?** **PARTIALLY SUPPORTED** — `E1` avoided the inline box with `+0.1305 m` clearance (`ABORTED` short of goal); `E2` steered around the 6 m wall and `SUCCEEDED`, but passed within `0.6056 m` center-to-AABB (`-0.2006 m` vs circumscribed `0.806 m`).
13. **Does closed-loop navigation retain localization stability?** **PARTIALLY SUPPORTED** — smooth tracking on `A–D` (`loc_disc ~0.5–1.9 m` on short goals; `D3` reached `map_dist=6.53 m` at `remaining=0.0` and overshot).
14. **Does Task 24 vertical alignment improve XY on 7 or 8 recordings?** **`7 / 9`** (regressions: `T22_dev_E_mixed_600s` `+0.0029 m` and `T22_rep_ext_nw_480s` `+0.0231 m`); Z improves on **`7 / 9`**.
15. **Does sensor-only DEM agreement persist across the complete matched grid sequence?** **SUPPORTED** — **`36 / 36`** live grids matched (`IoU min=0.9950`, `mean=0.9997`, `RMSE=0.75 mm`, `max=15.07 mm`).
16. **What remains unresolved before broader system integration?** Post-stop wheel-twitch damping (eliminating the `0.6–0.9 s` `normal_stop` misses in `C3,D3,D5,E1`), `APFController` overshoot handling (`D3`: `remaining_m=0.0` while `map_dist_m=6.53 m`) & box-avoidance abort (`E1`), tight wall clearance (`E2`), global vertical anchor, observation correlation/covariance calibration, and multi-world validation.

---

## Key Supporting Files
- [metrics.json](metrics.json) · [regression_test_results.json](regression_test_results.json) · [task24_independent_audit.csv](task24_independent_audit.csv) · [corrected_vertical_ablation.csv](corrected_vertical_ablation.csv)
- [session_results.csv](session_results.csv) · [navigation_goal_results.csv](navigation_goal_results.csv) · [waypoint_lifecycle.csv](waypoint_lifecycle.csv) · [navigation_events.csv](navigation_events.csv)
- [command_authority_timeline.csv](command_authority_timeline.csv) · [stop_verification_results.csv](stop_verification_results.csv) · [obstacle_safety_results.csv](obstacle_safety_results.csv) · [sensor_only_dem_equivalence.csv](sensor_only_dem_equivalence.csv)
- **Reproduce report:** `python3 tools/sim_test_supervisor/task25_report.py`
- Raw local runs (`runs/`, `sensor_dem/`) remain excluded from Git.
