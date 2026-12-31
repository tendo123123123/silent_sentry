# Task 14 — Gazebo Collision Diagnostics, Controller Verification & Test Safety

## Summary

- **Base commit:** `d03b09ad42a46ffccd02ea02ca5a81eaf8f5729c`
- **World:** `thar_desert` (Gazebo Harmonic, Bullet-Featherstone, headless, reused persistent world)
- **Production terrain / URDF / TRN / GTSAM / `gz.rviz`:** unchanged.

## 1. Confirmed Physical Collision Cause (Direct Gazebo Contact Evidence)

Using a temporary diagnostic spawn (`alpha_diag`, zero edits to repo URDF or world) with `<sensor type="contact">` attached to chassis, wheel, and steering links (Gazebo Harmonic default topic `/world/thar_desert/model/alpha_diag/link/<link>/sensor/<sensor>/contact`):

- **`base_footprint` contact (`base_collision`):**
  - `collision1`: `alpha_diag::base_footprint::base_footprint_fixed_joint_lump__base_collision_collision`
  - `collision2`: `terrain_with_vegetation::terrain_with_vegetation_link::terrain_with_vegetation_collision`
  - `position`: `(16.2881, 0.8604, 8.2621)` m (exact front face of `base_collision` at `x = 15.6061 + 0.685 = 16.291 m`)
  - `normal`: **`(-0.9979, +0.0361, -0.0535)`** (near-vertical `-X` blocking surface!)
- **Wheel contacts (all 3 reported wheels on smooth slope):**
  - `base_back_right_wheel`: `(15.1200, 1.2152, 7.9468)`, normal `(-0.0464, +0.1860, +0.9815)`
  - `base_front_left_wheel`: `(15.9918, 0.6332, 8.0968)`, normal `(-0.0500, +0.1832, +0.9818)`
  - `base_front_right_wheel`: `(16.0232, 1.1754, 7.9966)`, normal `(-0.0410, +0.1857, +0.9817)`
- **Counterfactual isolation (`alpha_diag_hi`, only `base_collision` raised `+0.50 m`):**
  - Zero chassis contact events (`timeout/empty`).
  - Drove straight past `x = 15.606 m` to **`(15.7902, 0.9572, 8.2371)`** (`+0.184 m` beyond the barrier in the same elapsed time).
- **Remaining uncertainty:** Because `terrain_with_vegetation_collision` is a single 2.2 GB baked mesh (`baked_world/meshes/terrain_with_vegetation.glb`), this report does **not** claim whether the near-vertical `-X` face is a baked low-height obstacle or a mesh step/seam without direct mesh triangle inspection.
- **Static SDF audit:** All wheel, steering, and chassis visual vs. collision shapes match; chassis ground clearance is `0.175 m` with `0.295 m` front overhang ahead of the front axle; `slip1`/`slip2` directly under `<link>` emit Gazebo SDF warnings.

## 2. Existing Terramechanic Stall Diagnostics (`stall_diag`)

- `stall_active_ever = True` (`122 / 176` samples), **first triggered at `sim_rel_s = 3.93 s`** — **`32.91 s` BEFORE the actual physical stall at `36.84 s`!**
- `slip_ratio` saturated to **`0.95`** (and `0.9412` at end) during ordinary flat-desert motion because `terramechanic_core.py` integrates open-loop IMU linear acceleration (`v_true_imu`).
- `zupt_active` stayed `False` throughout the physical stall (`zupt_during_stall_window = 0`) because rear drive wheels kept spinning at `+2.571 rad/s`.

## 3. End-to-End Steering Convention Verification (`steering`)

URDF steering joints use `rpy=(-pi/2, 0, 0)` and `axis=(0, 1, 0)` → world `-Z`, so positive joint angles produce a **RIGHT** turn. Both `ackermann_twist_controller.py:67` (`angular_vel = -msg.angular.z`) and `terramechanic_core.py:456-457` (`left/right_steer = -positions[...]`) compensate for this axis orientation.

| Phase | `cmd_v` (m/s) | `cmd_w` (rad/s) | Mean FL / FR Steer (deg) | GT Δyaw (deg) | Odom Δyaw (deg) | Mean `omega_kinem` (rad/s) | Mean IMU `gyro_z` (rad/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `left_cmd_pos_w` | `0.25` | `+0.10` | `-13.308 / -14.569` | `+23.733` | `+20.474` | `+0.0624` | `+0.0712` |
| `right_cmd_neg_w` | `0.25` | `-0.10` | `+13.587 / +12.245` | `-20.541` | `-19.066` | `-0.0570` | `-0.0621` |

- **Sign polarity:** End-to-end **consistent** (do NOT remove either sign inversion).
- **Confirmed inconsistency:** Inside/outside Ackermann steering angle magnitude is **inverted** because `ackermann_twist_controller.py:249` checks `if center_steering_angle > 0: left = inner` *after* negating `angular.z` (during a LEFT turn, `|FL| = 13.31° < |FR| = 14.57°` instead of inner-left > outer-right).

## 4. Ackermann Controller Shutdown Fix

- Fixed `ackermann_twist_controller.py` to catch `(KeyboardInterrupt, ExternalShutdownException)` and `RCLError` only when `not rclpy.ok()` (genuine errors re-raise), destroy node before calling `rclpy.shutdown()`, and never call `shutdown()` twice.
- Verified **`3/3` standalone `SIGINT` clean exits (`rc=0`, zero tracebacks)** — see [shutdown_test_results.json](shutdown_test_results.json) — plus **`6/6` automated unit tests** (`test_shutdown.py`).

## 5. Watchdog v2 Measurement Fixes & Regression Tests

Upgraded `tools/sim_test_supervisor/watchdog.py` (preserving Task 13 historical evidence):
- **A.** Separated `window_start_sim_rel_s = 36.48 s`, `physical_stall_onset_sim_rel_s = 36.84 s`, and `detection_sim_rel_s = 40.52 s` (`window_latency = 4.04 s`, `physical_latency = 3.68 s`).
- **B.** Recorded actual cleanup counts (`zero_cmd_attempts = 8`, `zero_cmd_successes = 8`, `zero_cmd_failures = 0`).
- **C.** Verified physical wheel stoppage from fresh `/joint_states` (`verified_stopped`, `20` fresh samples, max `|wheel_vel| = 0.0005 rad/s` on `stall_diag`, `4.94e-6 rad/s` on `steering`).
- **D.** Distinguished scheduled completion (`steering`: `completed`) from unexpected deadline expiry (`timeout`).
- **E.** Rejected empty/stale/missing/non-finite telemetry from verifying wheel stoppage.

**Regression tests (`59 passed, 0 failed, 0 skipped`):**
- Watchdog v1 + v2: `16/16` passed
- Ackermann shutdown: `6/6` passed
- `silent_sentry_eval`: `24/24` passed
- `silent_sentry_recorder`: `13/13` passed

## 6. Artifacts & Reproduction

- Plots: [wheel_rotation_vs_physical_motion.png](wheel_rotation_vs_physical_motion.png), [watchdog_timing.png](watchdog_timing.png), [steering_convention.png](steering_convention.png), [collision_geometry.png](collision_geometry.png)
- Summaries: [metrics.json](metrics.json), [collision_diagnostics.json](collision_diagnostics.json), [steering_convention_results.json](steering_convention_results.json), [watchdog_verification.json](watchdog_verification.json), [shutdown_test_results.json](shutdown_test_results.json)
- Scripts: [run_task14_diagnostics.py](run_task14_diagnostics.py), [run_contact_probe.py](run_contact_probe.py), [plot_task14.py](plot_task14.py)
- Raw logs/PIDs/intermediate per-run CSVs are kept local only.
