# Task 33 — Natural Obstacle Contact Verification, Watchdog Integrity and Single-Robot Simulation Safety

- **Starting commit:** `0fafcbcd56646c7d5802b60209f618ea178c40ab` (Task 32 Milestone 3)
- **Milestone 1 commit (watchdog `gt_recv_seq` + wall-clock eval fix, reproducible 3D GLB SAT analyzer, source-stamped `GzDynamicPoseObserver`, live safety runner, 13 unit tests):** `e9b180f7522b81ce7e8cbad34d1f9a109c12322a`
- **World / Robot:** Persistent headless Gazebo Harmonic `thar_desert` (Bullet-Featherstone 100 Hz, `RTF ≈ 1.00001`), robot `alpha`
- **ROS domains:** Live campaign `ROS_DOMAIN_ID=0` · Isolated 9-suite regression matrix `ROS_DOMAIN_ID=99`

---

## 1. Headline Results

| Metric | Value |
| --- | --- |
| Task 32 independent audit | **`15 / 15` items confirmed honestly** (`task32_independent_audit.csv`, `fig01`) |
| Watchdog P1 defect reproduced & fixed | `unchanged_seq`: `stale_telemetry @ 3.00 s` · `poll_seq v=0`: masked `running @ 10 s` · `poll_seq v=0.4`: wrong `immobilized @ 7.0 s` → fixed via `self.gt_recv_seq` + monotonic wall-clock evaluation (`13/13` tests) |
| Live Gazebo safety campaign | **`10 / 10` runs** (`A1–A4`, `B1–B2`, `D1–D4`); **real `WatchdogV3` active on moving `A2`, `A3`, `B1`, `B2`** |
| Live observer fault detection (`B1`, `B2`) | `B1_obs_interrupt`: **`missing_telemetry`** (`3.0517 s` wall / `3.05 s` sim) · `B2_obs_frozen`: **`stale_telemetry`** (`3.0495 s` wall / `3.05 s` sim) — **ZERO false `immobilized`!** |
| Source-stamped Gazebo pose (`dynamic_pose/info`) | **`6,335` samples at `50.0 Hz`**, **`0` duplicate source timestamps, `0` reversals** across all 10 sessions |
| Real action UUID matching / post-term dispatches | **`9 / 9` exact UUID matches** · **`0` measured post-term dispatches** across all 9 SBLP sessions |
| Stop verification (`10/10` sessions recorded) | **`8 / 10` normal verified** · `2 / 10` fallback invoked & verified (`A1`, `A3`: `chassis_observer_clock_duplicate`, `68` pubs each) |
| Dynamic GLB parse (`terrain_with_vegetation.glb`) | **`56,123,490` tris**, `37` materials, `VIS == COL`, `Draca_*` included proportionally (`fig14`, `fig16`) |
| Historical 3D triangle-vs-OBB SAT results | **`Task13_14_immob`: `2` `cheiridopsis_succulent` tris HIT `base_collision`** (`real R/P/Y`) · `B1_end`/`C1_end`: **`0` SAT hits at level attitude, `0/25` vertex hits `±15°` (`INCONCLUSIVE`)** |
| Direct Gazebo contact probes (untouched world) | Sand drop: **`261` blocks** · 2 m hover: **`0` blocks** · Succulent drop (`16.29,0.86`): **`218` blocks** (all report single entity `terrain_with_vegetation_collision`) |
| 9-suite XML + pytest regression (`ROS_DOMAIN_ID=99`) | **`325 / 325` unique passed** (`72` GTest + `253` pytest, `94` CTest wrappers excluded, **`0` failed, `0` skipped**) |

> See also [confirmed_defects.md](confirmed_defects.md) and [limitations.md](limitations.md).

---

## 2. Honest Subsystem Verdicts

| Subsystem | Verdict | Evidence Basis |
| --- | --- | --- |
| Watchdog telemetry integrity | **SUPPORTED** | P1 polling-sequence defect reproduced & fixed (`gt_recv_seq` + wall-clock eval); `13/13` unit tests + live `B1`/`B2` prove `missing`/`stale` instead of false `immobilized` |
| Source-stamped chassis sensing | **SUPPORTED** | `GzDynamicPoseObserver` captured `6,335` samples at `50.0 Hz`, `0` dup/rev source timestamps (`source_pose_integrity.csv`) |
| Session termination & UUID accounting | **SUPPORTED** | `9/9` exact UUID matches, `0` post-term dispatches measured from raw timestamps across `A2, A3, B1, B2, D1–D4` |
| Stop verification | **PARTIALLY SUPPORTED** | `10/10` sessions recorded (`8/10` normal verified, `2/10` fallback verified); unstamped `/ground_truth/pose` duplicates still trigger `chassis_observer_clock_duplicate` |
| Historical natural-obstacle attribution | **PARTIALLY SUPPORTED** | `Task13_14_immob` confirmed 3D succulent intersection (`2` tris + live drop `218` blocks); `B1`/`C1` remain **`INCONCLUSIVE`** due to missing roll/pitch & contact logs |
| Natural-world direct contact attribution | **NOT SUPPORTED** | Single baked-world collision entity cannot distinguish sand from vegetation without independent 3D geometry attribution |
| Reproducibility & reporting integrity | **SUPPORTED** | Zero hardcoded triangle counts / dispatch counts / UUID inferences; committed `task33_glb_audit.py`; `325/325` unique tests passed |

---

## 3. Answers to All 19 Mandatory Final Questions (P9)

1. **Was the watchdog polling-sequence defect confirmed?** **Yes** (`fig02`, `fig03`): exact match to reviewer (`stale_telemetry @ 3.0 s` vs masked `running @ 10 s` / wrong `immobilized @ 7.0 s`). Fixed in `e9b180f`.
2. **Can stale telemetry now be distinguished from real physical immobilization?** **Yes** — live `B1_obs_interrupt` fired `missing_telemetry` (`3.05 s`) and `B2_obs_frozen` fired `stale_telemetry` (`3.05 s`).
3. **Was `WatchdogV3` exercised during actual moving sessions?** **Yes** — enabled and active on `A2_motion_wd`, `A3_motion_stop_wd`, `B1_obs_interrupt`, `B2_obs_frozen` (plus stationary `A1`).
4. **Does watchdog evaluation continue during clock failures?** **Yes** — moved to monotonic wall time (`0.20 s`) in `nav_supervisor.py`; verified by `test_p1_7_frozen_sim_clock_triggers_sim_paused` and `test_p1_8_backward_sim_clock_triggers_reset`.
5. **Were source-stamped chassis measurements obtained?** **Yes** — `GzDynamicPoseObserver` on `/world/thar_desert/dynamic_pose/info` (`50.0 Hz`, `0` dup/rev across `6,335` samples).
6. **Were all applicable physical stops independently verified?** **Yes** (`10/10` recorded): `8/10` normal verified; `2/10` (`A1`, `A3`) tripped `chassis_observer_clock_duplicate` and verified cleanly in bounded fallback.
7. **Were cancellation UUIDs genuinely matched?** **Yes** — `9/9` exact UUID matches from real recorded `ACCEPTED`/`CANCELED` UUIDs (`cancellation_uuid_results.csv`).
8. **Were post-termination dispatches measured directly?** **Yes** — computed directly from raw `sblp_events.jsonl` timestamps relative to `term_req_t_s`: **`0`** across all 9 SBLP sessions.
9. **Does the original GLB contain selectively excluded vegetation collision geometry?** **No** — both `<visual>` and `<collision>` in `baked_world/model.sdf` reference the identical `56,123,490`-triangle `terrain_with_vegetation.glb`.
10. **Are the visual and physics geometry interpretations independently verified?** **Yes** — SDF roll `1.57 rad` matches live Gazebo `/world/thar_desert/pose/info` quaternion (`qx=0.70682518, qw=0.70738827`) to `1e-16`.
11. **Were historical robot orientations reconstructed?** **Yes** — `Task13_14_immob`: real `R=-10.574°, P=-2.755°, Y=-0.365°`; `Task31_B1_end`: real `Y=+92.22°` (`R/P` unavailable); `Task31_C1_end`: real `Y=+88.16°` (`R/P` unavailable).
12. **Did Task31 B1 actually intersect vegetation?** **`INCONCLUSIVE` (0 hits at level attitude)** — `yacca_leaf_01` sits at `rel_z ∈ [+0.420, +4.773] m` above the `+0.3825 m` chassis roof (`0` SAT hits, `0/25` vertex hits across `±15°` R/P sweep; R/P & direct contact unrecorded).
13. **Did Task31 C1 actually intersect vegetation?** **`INCONCLUSIVE` (0 hits at level attitude)** — `yacca_leaf_01` sits at `rel_z ∈ [+0.422, +4.985] m` (`0` SAT hits, `0/25` vertex hits across `±15°` R/P sweep; R/P & direct contact unrecorded).
14. **Did Task13–14 immobilization involve a succulent?** **Strong geometric confirmation** — with real `R/P/Y`, `2` actual `cheiridopsis_succulent` triangles pierce Alpha's `base_collision` box (`3d_int=True`), and a live drop probe confirmed real Bullet collision (`218` blocks). Historical force contact itself was unrecorded.
15. **Were direct natural-object contact events observed?** **Yes (via controlled probe)** — sand drop (`261` blocks), hover (`0` blocks), succulent drop (`218` blocks). Production Alpha has no contact sensor yet.
16. **Can individual materials be attributed reliably from contacts with the combined baked-world mesh?** **No** — sand and succulent contacts both emit `terrain_with_vegetation::terrain_with_vegetation_link::terrain_with_vegetation_collision`.
17. **Which historical conclusions require correction?** Task 32's implication that `B1`/`C1` hit `yacca` plants (overstated from 2D XY proximity), Task 32's `fig31` zero-yaw footprints, `fig29` missing `Dracaena`, `fig30` hardcoded counts, hardcoded `post_term_dispatches=0`, and inferred `cancel_uuid_matched`.
18. **Which findings remain inconclusive?** Dynamic contact forces during historical `Task13_14`, `B1_end`, and `C1_end` (no historical contact sensor; `B1`/`C1` missing R/P).
19. **What additional evidence is required before declaring single-robot failure containment validated?** Diagnostic Alpha contact sensors on chassis/wheels, full R/P/Y logging in `traj.jsonl`, source-stamped chassis pose integration into production stop verification, and East-edge TRN coverage fixes.
