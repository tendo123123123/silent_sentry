# Task 60 — Actuation Safety Contract

## Scope and Distinction

This document defines the hardened EMCON actuation-health, synchronized startup
preflight, fail-closed startup gate, and runtime guard implemented in Task 60
Milestone 2.

Every scenario in `fault_matrix_e1_e14.csv` is explicitly marked
`verification_mode=deterministic_test_double`. **Test-double verification does
not replace live Gazebo fault injection**; live verification status is tracked
separately during Task 60 Milestone 4 campaigns.

## Implemented Hardening

### 1. C++ `emcon_hardware_interface` (`actuation_health.hpp`, `emcon_system_interface.{hpp,cpp}`)

Fixes Task 59 `P0.12`, `P0.13`, and `P0.14`:

- **Direct `drive_permitted` enforcement (`P0.12`):** `emcon_system_interface.cpp`
  now gates final rear-wheel velocity commands with
  `(!hsnap.healthy || !all_pubs_conn || !asnap.drive_permitted)`.
- **Fault latching (`P0.13`):** Once `ACTUATION_FAULT` is entered (timeout,
  disconnected publisher/feedback, runtime non-finite command, prolonged zero or
  opposite-direction wheel response), zero commands do **not** clear the latch.
  Clearing requires explicit `clearFaultAfterVerification()`, which transitions
  to `READY` with `awaiting_zero_rearm_ = true`. `SAFE_HOLD` requires full
  `reset()`.
- **Opposite-direction detection:** When a nonzero command produces wheel
  velocity above `responding_vel_rad_s` with opposite sign (`cmd * vel < 0`),
  the wheel is rejected (`wrong_direction_yet` -> latched `wrong_direction`).
- **Zero-command re-arm guard:** After any feedback or publisher interruption
  once `ever_ready_` is true, stale nonzero commands remain blocked until a
  zero command is observed.
- **Pre-activation vs runtime non-finite separation (`P0.14`):** Tracks
  `pre_act_nonfinite_rejected` and `runtime_nonfinite_rejected` independently.
  On runtime non-finite velocity commands, `0.0` is immediately published so a
  prior nonzero velocity command cannot persist.

Built and tested via `colcon build --packages-select emcon_hardware_interface`
and `ctest -R "test_feedback_health|test_actuation_health"` (`2/2` suites passed,
including `FaultLatchesAcrossZeroCmdAndOppositeDirectionDetected` and
`ReconnectBlocksStaleNonzeroCommandUntilZeroSeen`).

### 2. Python Preflight & Fail-Closed Startup Gate (`task60_actuation_safety.py`)

Fixes Task 59 `P0.10` and `P0.11`:

- **Synchronized wheel response:** Both `bl` and `br` must satisfy
  `sgn * vel >= min_sync_wheel_rad_s` on the **same** timestamped `JointState`
  sample (eliminating window-max false passes).
- **Pre-vs-during steering delta:** Steering response is measured relative to
  the pre-pulse baseline (`pre[-1]`, else `during[0]`).
- **Sim-clock freshness & prerequisites:** Rejects paused simulation, frozen
  sim-clock stamps, insufficient clearance (`< 1.5 m`), and insufficient
  geofence margin (`< 2.0 m`).
- **Post-pulse rest verification:** Requires `stop_consec_samples=3` consecutive
  post-pulse samples with `|bl|, |br| <= 0.05 rad/s`.
- **Fail-closed startup gate:** `startup_gate_decision()` returns
  `allow_sblp_launch=False`, `robot_status=ACTUATION_UNAVAILABLE`, and
  `record_as_healthy_mission=False` whenever preflight fails.

### 3. Deterministic Fault Matrix (`fault_matrix_e1_e14.csv`)

- **Command:** `python3 tools/sim_test_supervisor/test_task60_actuation_fault_matrix.py`
- **Result:** `14/14 PASSED` (`E1`–`E14`, all `deterministic_test_double`).
- **Cases covered:** healthy startup/stop (`E1`), missing wheel feedback (`E2`),
  invalid/disconnected publisher (`E3`), zero wheel response (`E4`), single-drive
  wheel failure (`E5`), steering failure (`E6`), opposite-direction response
  (`E7`), runtime non-finite command (`E8`), controller process loss (`E9`),
  reconnect stale-cmd zero re-arm (`E10`), exhausted startup retries (`E11`),
  simulation pause handling (`E12`), single-robot fault peer isolation (`E13`),
  and post-pulse stop failure (`E14`).

## Honest Limitations

- Root-cause `gz-transport` discovery mechanism from Task 59 `P0.9` remains
  classified as process-scoped outbound publication failure; no unsupported
  claim is made about internal `NodeShared` or NIC mechanics.
- `E1`–`E14` are deterministic software/test-double checks. Only cases directly
  observed in live Gazebo runs during Milestone 4 may be cited as live-verified.
