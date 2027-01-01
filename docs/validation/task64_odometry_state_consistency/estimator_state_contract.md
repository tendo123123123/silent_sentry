# Task 64 — `WheelImuStallGate` State-Transition Contract

This contract governs `ugv_estimation::WheelImuStallGate` (`stall_gate.hpp`) and its instance ownership inside `ugv_estimation::FuserNode` (`fuser_node.hpp/.cpp`).

## 1. Ownership & Lifecycle
- **Per-instance ownership:** `FuserNode` owns `WheelImuStallGate stall_gate_` as a private member protected by `state_mtx_` (no `static thread_local`). Two `FuserNode` instances on the same executor thread never share state, and callbacks on different threads observe the same instance state.
- **Explicit resets:** `stall_gate_.reset()` is invoked on:
  - `on_configure()`
  - `on_activate()`
  - `on_cleanup()`
  - Simulation **clock reset** (`SensorIngestStatus::REJECTED_CLOCK_RESET`) in `wheel_callback` or `imu_callback`
  - **Disabled transition** (`enabled == false`): clears `active_` and `accum_s_` cleanly so returning to `enabled == true` starts from an unprimed state and disabled updates always report `active = false`, `effective_vx = vx`.

## 2. State-Transition Rules (Deterministic, Zero Ground Truth)
Existing thresholds are **preserved** (no retuning from `J1–J3` outcomes):
- `min_wheel_speed_mps = 0.05`
- `min_kin_yaw_rad_s = 0.015`
- `trigger_ratio = 0.12`
- `clear_ratio = 0.25`
- `clear_speed_mps = 0.03`
- `trigger_accum_s = 3.0`
- `max_accum_s = 10.0`
- `decay_rate = 2.0`
- `ambiguous_decay_rate = 0.5` (bounded decay when yaw evidence is **not** actively confirming a stall — eliminates indefinite latching!)
- `stale_imu_decay_rate = 1.0`
- `stale_imu_clear_accum_s = 0.5`

Per valid fresh-IMU sample with `dt > 0`:
1. **Active stall evidence (`|vx| >= 0.05`, `|ω_kin| >= 0.015`, `|ω_imu| < 0.12·|ω_kin|`):**
   - `accum_s = min(max_accum_s, accum_s + dt)`.
2. **Clear evidence (`|vx| < 0.03` OR `|ω_imu| >= 0.25·|ω_kin|`):**
   - `accum_s = max(0.0, accum_s - decay_rate * dt)`.
3. **Ambiguous / non-stall evidence (neither 1 nor 2 — specifically the `0.12 <= ratio < 0.25` hysteresis band OR the near-straight band `|ω_kin| < 0.015` where `|ω_imu| < 0.25·|ω_kin|`):**
   - **Never freezes `accum_s` indefinitely!** Decays smoothly at `ambiguous_decay_rate * dt` (`0.5×`):
     - An active gate clears in finite time (`<= accum_s / 0.5`, e.g., `8.0 s` from `4.0 s`) once sustained stall evidence ceases.
     - Brief dips into the ambiguous band during a real stall still preserve hysteresis so the gate does not chatter off instantaneously (decay `0.5×` vs build `1.0×`).
4. **Stale / non-finite IMU:** decays at `stale_imu_decay_rate * dt`; clears when `accum_s < stale_imu_clear_accum_s`.
5. **Invalid / non-finite `vx`, `omega_kin`, or `dt <= 0`:** leaves `accum_s_` and `active_` unchanged (does not advance or clear) and passes `effective_vx = vx` (caller rejects invalid samples before calling `update()`).
6. **Diagnostic / integration agreement:** `active == (effective_vx == 0.0 && vx != 0.0)` whenever enabled; `transitioned_active` and `transitioned_cleared` fire strictly on boolean edges of `active_`.

## 3. Pose / Twist Contract
- `pure_odom_to_base_` integrates `effective_vx * dt` (not raw `vx`).
- Inside `publish_odometry()`, published `odom_msg.twist.twist.linear.x` reports **`last_effective_vx_`** (the gated velocity actually integrated into `odom -> base_footprint`) so a stall-suppressed sample **never** publishes a nonzero forward twist alongside a stationary continuous pose!
- Raw wheel velocity remains available in optional read-only diagnostics (`input_vx` vs `effective_vx`).

## 4. Documented Limitation (Honesty Boundary)
- Ambiguous yaw evidence (`0.12 <= |ω_imu|/|ω_kin| < 0.25` or `|ω_kin| < 0.015`) **cannot prove physical motion** — it simply fails to provide ongoing stall evidence. Decaying at `0.5×` guarantees bounded suppression duration without retuning trigger thresholds, while retaining full suppression during active confirmed stalls (`|ω_imu| < 0.12·|ω_kin|`).
- Pure straight-line wheel spin (`|ω_kin| < 0.015`) remains undetectable by a yaw-rate-only gate.
