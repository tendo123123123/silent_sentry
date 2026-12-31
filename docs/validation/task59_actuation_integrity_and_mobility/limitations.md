# Task 59 — Limitations & Honest Negative Findings

## Explicit Claim Verdicts (P10 Summary)

| Claim / Objective | Verdict | Basis |
|---|---|---|
| Zero-motion root cause isolated beyond hypothesis | **SUPPORTED** | `54`-trial live probe (`7/54 = 13.0%` failures); `0/2` in-process recreate vs `4/4` out-of-process `gz topic -p` |
| Gazebo `JointController` plugins defective | **NOT SUPPORTED** | `4/4` fresh-process `gz topic -p` commands immediately spun wheels to `2.0 rad/s` |
| `HasConnections()` reliably detects dead outbound `gz-transport` | **NOT SUPPORTED** | `F4_3bot_norm/beta` reported `hc=(1,1,1,1)` while `gz topic -i` reported `No subscribers` |
| Process-level 4-joint preflight restart eliminates startup zero-motion | **SUPPORTED** | `0/18` zero-motion runs in Task 59; `J1_baseline/gamma` caught & healed live on attempt 1 |
| Standalone `Replay v18` independently audits TA dispatches | **SUPPORTED** | `6/6 PASS`, `78/78` TA dispatches audited, zero `v16` dependency, `25/25` unit tests |
| `P5` `reject_infeasible_initial_arc` rejects `P0.16` counterexample | **SUPPORTED** | `8/8` candidates rejected as `NO_FEASIBLE_TESTED_DEPARTURE`; empty cloud -> `NO_RETURNS_OBSERVED` |
| `t59_a3` improves pooled `J1–J3` `<= 2 m` arrivals, path, moving time, and coverage vs Task 59 `baseline` | **SUPPORTED** | `le2m: 31->41`, `path: 1082.6->1224.7 m`, `mov_s: 3046.6->3268.3 s`, `ref_m2: 15564->19252`, `mean_iou: 0.7589->0.8501` |
| `t59_a3` eliminates `SAFE_HOLD` entries | **NOT SUPPORTED** | `SAFE_HOLD` rose from `3` (`820.65 s`) to `6` (`986.55 s`); `J3_t59_a3` had `mov3 = 24.38 s` vs `161.68 s` baseline |
| Reliable `<= 2 m` autonomous mobility recovery demonstrated | **NOT SUPPORTED** | Of `19` recovery actions, `2` returned `SUCCEEDED`: `J2_t59_a3/beta w013` (`phys_err=2.24 m`, just outside `2 m`) and `J2_baseline/alpha w005` (`phys_err=14.84 m`, drift-contaminated) |
| Generalization to unused held-out seeds `J4` / `J5` | **INCONCLUSIVE** | `J4` (`4931/5003/5101`) and `J5` (`5209/5303/5413`) intentionally preserved unused for future validation |
| `t58_a5` isolated ablation re-run under Task 59 M2 preflight | **INCONCLUSIVE** | Task 59 compared `baseline` vs `t59_a3` directly; historical Task 58 `t58_a5` is shown for reference only |
| Root cause of multi-NIC `gz-transport13` `NodeShared` blackhole fixed inside Gazebo/upstream library | **NOT SUPPORTED** | Workaround operates at process-restart level (`bot_controller.launch.py`); persistent world keeps `GZ_IP` unset on `tcp://172.18.0.1:*` |

## Additional Caveats

- `J2_t59_a3` and `J2_baseline` required offline re-enrichment after fixing a `state_timeline` window-start rule (`tl[0]=(0.0,'ACTIVE')` skipped by `t >= ws - 10.0`). No live simulation data were altered or re-run; original raw logs remain intact under `runs/` (excluded from Git).
- The `gz model --list` call transiently timed out once immediately after campaign teardown before succeeding cleanly on retry (`terrain_with_vegetation` only).
- `J3_t59_a3` improved `alpha` dramatically (`234.62 m`, `13/16 <= 2 m`) while `beta` stalled early (`2.55 m`) and `gamma` entered `SAFE_HOLD`, showing that terrain-aware routing alone does not solve local physical entrapment or recovery.
- Uncommitted working-tree modification to `tools/sim_test_supervisor/task57_replay_v16.py` remains untouched and documented truthfully; `task59_replay_v18.py` has zero dependency on it.
