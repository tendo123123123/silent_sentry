# Task 13 — Gazebo Immobilization Investigation & Simulation Test Safeguards

## Summary

- **Base commit:** `a1b7edaca736bdeae98679f00a1881154b59d9d4`
- **World:** `thar_desert` (Gazebo Harmonic, Bullet-Featherstone, headless, reused persistent world)
- **Robot:** `alpha` (spawned at `(0, 0, 8.0)`)

## 1. Confirmed Immobilization Findings

The Task 12 immobilization at `world x ≈ 15.605 m, y ≈ 0.87–0.91 m, z ≈ 8.24 m` reproduced across **three independent approaches** (Task 12, Task 13 Exp C, and pure-straight `w = 0.0` re-approach after reversing).

- **Confirmed wheel slip (from `/joint_states`, not inferred solely from odometry):**
  - During forward stall, rear drive wheels rotated continuously at `+2.571 rad/s`, while front passive wheels dropped to `≈ 0 rad/s` (`-0.011` to `+0.004 rad/s`) and GT `x` stayed within `15.6034–15.6051 m`.
- **Ruled out:**
  - Steering joint constraint or `turn_left` command: pure straight re-approach (`v = +0.45, w = 0.0`) from `(14.025, 0.947)` stopped at the exact same `x = 15.6048 m`.
  - Controller command persistence or permanent joint lock: commanding reverse (`v = -0.45, w = 0.0`) immediately freed `alpha` (`15.6041 → 14.0253 m`, all four wheels rolling `-2.571` to `-2.582 rad/s`).
  - Tall visible obstacle/bush/wall in 3D LiDAR FOV: `/scan/points` reported `0` points in `chassis_band` (`z ∈ [-0.2, 0.3] m`) and `0` points above `0.3 m` — identical to unobstructed `(0, 0)` and `(5.39, 0.45)`.
- **Remaining uncertainty:** `alpha` defines no `<contact>` sensor in `bot.urdf.xacro`, so Gazebo publishes no contact-force/link topic to identify which collision link or exact sub-LiDAR triangle/seam in `baked_world/meshes/terrain_with_vegetation.glb` blocks forward motion at `x ≈ 15.605 m`.
- **Note:** Stopping the experiment via the simulation watchdog prevents prolonged bogus runs; it does **not** solve the underlying terrain/mesh barrier or localization accuracy.

## 2. TRN Count Reconciliation (Task 12)

- **Logged acceptances:** `69` (`Global DEM match success` in `03_localization.log`).
- **Recorded corrections:** `68` (`trn_corr` in driver output).
- **Cause:** The first TRN publish fired at wall `1797765912.923 s`, **`10.69 s` before** the Task 12 driver started recording (`1797765923.613 s`).

## 3. Supervised Gazebo Experiments

Watchdog: `tools/sim_test_supervisor/watchdog.py` (`SimulationWatchdog`, isolated from all production ROS packages; ground truth used strictly for evaluation and emergency stop).

| Experiment | Exit Reason | Sim Span (s) | GT Distance (m) | Stall Onset (s) | Detection (s) | Latency (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `B_stationary` | `timeout` (expected; did not falsely trip) | `12.04` | `0.0000` | — | `12.04` | — |
| `A_unobstructed` | `timeout` (expected; drove cleanly) | `18.03` | `5.3707` | — | `18.03` | — |
| `C_task12_repro` | **`immobilized`** (caught & zeroed) | `40.67` | `15.6051` | `36.65` | `40.67` | **`4.02`** |

All exits sent `8` repeated zero `Twist` commands inside `finally:`.

## 4. Regression & Shutdown Verification

- `pytest -v tools/sim_test_supervisor/test_watchdog.py`: **`11 passed, 0 failed`** (`0.12 s`) covering normal motion, intentional stationary, immobilization, missing/non-finite telemetry, stale telemetry, sim pause, sim clock reset, timeout, interruption, exception cleanup, and zero post-failure commands.
- `odom_visualizer_node.py` shutdown fix: **`3/3` standalone `SIGINT` runs exited with code `0` and zero tracebacks/shutdown exceptions**; all `5/5` exception-visibility checks passed (genuine `RCLError` when `rclpy.ok()` and `RuntimeError` remain raised). See [shutdown_test_results.json](shutdown_test_results.json).

## 5. Artifacts & Reproduction

- Plots: [command_vs_physical_motion.png](command_vs_physical_motion.png), [immobilization_timeline.png](immobilization_timeline.png)
- Data: [metrics.json](metrics.json), [summary_trajectory.csv](summary_trajectory.csv), [shutdown_test_results.json](shutdown_test_results.json)
- Scripts: [run_experiments.py](run_experiments.py), [plot_results.py](plot_results.py)
- Raw logs/PIDs/intermediate files (`robot_*.log`, `*.pid`, etc.) are kept local only.

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash

# 1. Run watchdog deterministic regression tests
pytest -v tools/sim_test_supervisor/test_watchdog.py

# 2. Spawn alpha headless (with thar_desert already running)
ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha launch_rviz:=false

# 3. Run supervised experiments (respawn alpha between A/B and C for clean start)
python3 docs/validation/task13_immobilization/run_experiments.py --mode B_stationary --out-dir docs/validation/task13_immobilization
python3 docs/validation/task13_immobilization/run_experiments.py --mode A_unobstructed --out-dir docs/validation/task13_immobilization
python3 docs/validation/task13_immobilization/run_experiments.py --mode C_task12_repro --out-dir docs/validation/task13_immobilization

# 4. Generate plots
python3 docs/validation/task13_immobilization/plot_results.py

# 5. Stop robot launch (SIGINT) and despawn alpha (leave world running)
gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "alpha" type: MODEL'
```
