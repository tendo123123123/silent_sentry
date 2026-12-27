# Task 49 — Independent Three-Robot SBLP Navigation Architecture

## Namespace-Isolated Production Fleet (Max 3 Robots)

Each robot runs an identical, fully isolated ROS 2 namespace stack inside the single persistent headless Gazebo Harmonic `thar_desert` world:

- `/alpha/` (`Region_A: [-25, 50] × [-35, 40]`, `5,625 m²`, spawn `(0, 0)`)
- `/beta/` (`Region_B: [60, 140] × [-55, 20]`, `6,000 m²`, spawn `(95, -15)`)
- `/gamma/` (`Region_C: [-30, 50] × [50, 120]`, `5,600 m²`, spawn `(10, 80)`)

Per-robot stack: `robot_state_publisher`, `ros_gz_bridge` (`/clock` stripped), `bot_controller`, `ugv_localization` (`localization_profile:=task24`, `zero_delta_debounce_s:=0.10`), `ugv_obstacle`, Nav2 + `APFController` (`enable_clear_turn_speed:=true`), and production **`sblp_planner/sblp_goal_generator`** (`l_min=8.0`, `l_max=80.0`, `levy_beta=1.8`, `terrain_cost_threshold=0.8`, `use_terrain_gating:=true`).

## Shared Infrastructure

- Single fleet-level `/clock` bridge (`fleet_clock_bridge`).
- Asynchronous read-only observer (`T49AsyncObserver`) with bounded retrospective exact acquisition-time TF resolution (`P4.1`).
- Active `SimulationWatchdogV3` evaluated continuously per robot.
- Exact SAT convex-polygon clearance (`task48_motion.py`) & spatial-union coverage evaluator (`task49_coverage.py`).
- Separate-process asynchronous replay verifier v8 (`task49_replay_verify.py`).

## Asynchronous Execution Contract

Zero waypoint synchronization barriers exist between Alpha, Beta, and Gamma. Each robot owns an independent `random.Random(seed)` instance, `SBLPSessionManager`, `NavigateToPose` action server, and TF tree. Normal completion, abort, cancellation, or rejection of one robot's goal never blocks or restarts peer sessions.
