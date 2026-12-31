# Task 59 — Zero-Motion Root-Cause Analysis

## Summary

The zero-motion failures observed in Task 57 (`H2_t57_a5/beta`, `H3_t57_a5/beta`), Task 58 (`J1_t58_a5/beta`, `J2_t58_a5/alpha`), and Task 59 live probes (`7/54 = 13.0%` robot-trials) originate in **per-process outbound `gz-transport13` publication failure inside `ros2_control_node` (`EMCON`)**, not in terrain geometry, wheel slip, controller logic, EMCON clamping, or Gazebo `JointController` physics plugins.

## Evidence Chain (54 Live Probe Robot-Trials)

1. **Historical logs (Task 57–58):**
   - All 4 failing robot-runs received `9,698–16,741` nonzero `ackermann_twist_controller` `CMD: linear=` lines, reported healthy EMCON feedback (`valid_msgs=10..18, rejected=0`), and recorded `0` EMCON clamp warnings.
   - Passive front wheels showed settling noise (`4e-5..9e-5 rad/s`), while rear drive wheels held literally **`0.00000 rad/s`** — proving Gazebo's `JointController` actively held target `cmd_vel = 0.0`.
2. **Pre-fix probe (`F_probe_20261230T161109Z`, 21 trials, 3 failures = 14.3%):**
   - `F5_3bot_rev/alpha`: `bl=2.096 rad/s (has_conn=1)`, `br=0.000 rad/s (has_conn=0 for all 19.5 s)`, `steer=0.035 rad`.
   - `F6_beta_respawn_3/beta`: `bl=0.000`, `br=0.000`, `steer=0.002` — exact twin of `H2/H3/J1/J2`.
   - `F7_3bot_repeat_2/alpha`: `bl=2.096`, `br=1.970`, `steer=0.035 rad` (`bl` later dropped to `has_conn=0`).
3. **Post-fix v1 probe (`F_probe_postfix_20261230T162721Z`, 18 trials, 2 failures = 11.1%):**
   - `F7_3bot_repeat_1/gamma` recovered live via unadvertise-then-readvertise (`rv=(1,1,1,1)` -> `hc=(1,1,1,1)` -> `FULL_OK`, `path=1.62 m`).
   - `F4_3bot_norm/beta` and `gamma` reported **`hc=(1,1,1,1)`** (`rv=0, ok=1677, fail=0`), yet `EmconActuationHealth` correctly tripped `ACTUATION_FAULT (both_wheels_zero_response, elapsed=6.00s)`.
   - **Causal proof:** A fresh-process `gz topic -p` CLI immediately drove both `beta` and `gamma`'s `bl` wheel to **`2.000 rad/s` (`gz_p=2.0`)**, and `beta`'s `EMCON` kept calling `Publish(0.0)` 800+ more times without stopping the wheel. `gz topic -i` on `beta` printed `No subscribers on topic` while `EMCON` reported `HasConnections() == 1`.
4. **Post-fix v2 probe (`F_probe_postfix_v2_20261230T164147Z`, 15 trials, 2 failures = 13.3%):**
   - `F4_3bot_norm/alpha` and `F5_3bot_rev/beta` recreated `gz_pub_node_` **3 times (`pnode_rv=3`, `rv=(3,3,3,3)`)** inside `ros2_control_node` with **0/2 recovery**.
   - Fresh-process `gz topic -p` succeeded **2/2** (`gz_p=2.0`) on the exact same Gazebo entities.
   - This matches `gz-transport13`'s shared per-process `NodeShared` singleton architecture: once outbound `ZMQ_PUB` fails on startup on this multi-NIC host (9 Docker bridges `172.17..172.25.0.1`, `GZ_IP` unset, endpoints bound to `tcp://172.18.0.1:*`), recreating `gz::transport::Node` in the same process does not recover.

## Confirmed vs Ruled-Out Causes

| Hypothesis | Status | Evidence |
|---|---|---|
| Outbound `gz-transport13` startup failure in `ros2_control_node` (`NodeShared`) | **CONFIRMED** | `7/54` (`13.0%`) live rate; `0/2` in-process recreate vs `4/4` out-of-process `gz topic -p`; matches Task 57/58 `4/36` (`11.1%`) rate |
| `HasConnections()` false positive (`1` when `gz topic -i` shows no subscribers) | **CONFIRMED** | `F4_3bot_norm/beta` (`hc=(1,1,1,1)`, `gz topic -i: No subscribers`, `gz_p=2.0`) |
| Gazebo `JointController` / `JointPositionController` plugin defect | **RULED OUT** | `4/4` fresh-process `gz topic -p` commands immediately spun wheels to `2.0 rad/s` |
| EMCON feedback clamp (`actual_vel_clamps`) | **RULED OUT** | `clp=0`, `healthy=1`, `rej=0` across all failing runs |
| `ackermann_twist_controller` / `forward_velocity_controller` | **RULED OUT** | `fvc_nz` and `emcon_nz` delivered full nonzero commands (`2.096/1.904 rad/s`) |
| Terrain / wheel slip / obstacle blocking | **RULED OUT** | Same failure occurred in open space with `0.00000 rad/s` rear wheel velocity |

## Remediation

Because `NodeShared` is process-scoped, **restarting only the failing robot's `bot_controller.launch.py` process** under an active 4-joint preflight check (`bl`, `br`, `fl_steer`, `fr_steer`) spawns a brand-new OS process and `NodeShared` singleton. With failure rate `p ≈ 0.13`, 4 attempts reduce residual startup failure probability to `p^4 ≈ 0.0003`.
