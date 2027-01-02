# Task 67 — Experiment Hygiene Contract

Reusable infrastructure: `tools/sim_test_supervisor/experiment_lifecycle.py` (extending `task38_lifecycle.py`).

## Mandatory Phases Around Every Independent Trial

1. **Preflight (`preflight_environment_check`):** Confirm zero residual project-owned processes, clean three-state Gazebo entity absence (`ABSENT`, never `UNKNOWN`), zero active orphan native IMU/LiDAR publishers, empty/expected ROS graph (`--no-daemon`), single clock authority, and advancing `/world/thar_desert/stats`.
2. **Startup stabilization barrier:** Wait condition-based (bounded timeout) for entity presence, valid settled starting pose, exactly `1` publisher per required sensor/output stream (`verify_fresh_sensor_streams` with retries), advancing source timestamps, finite payloads, and active lifecycle nodes.
3. **Message isolation (`SessionIsolationBuffer`):** Drain callbacks before opening the window, record `epoch_sim_ns`, reject pre-epoch dynamic messages separately, detect clock resets (creating a new epoch), and preserve valid transient-local static transforms/descriptions/maps.
4. **Runtime monitoring:** Track publisher counts/GIDs, duplicates, conflicting same-stamp payloads, timestamp reversals, stale age, gaps, clock discontinuities, and unexpected command/sensor publishers.
5. **Teardown (`terminate_owned_process_groups` + `verify_robot_removal`):** Always inside exception-safe `finally` blocks: stop dispatches, resolve actions, request zero velocity, observe continuous terminal rest, flush recordings, staged `SIGINT → SIGTERM → SIGKILL` with descendant confirmation (`list_pgid_pids`), remove entities, confirm `ABSENT` + silent native IMU, release ROS contexts, clear dynamic buffers, verify persistent world continues advancing.
6. **Inter-trial cleanliness gate (`verify_clean_environment`):** All 11 verdicts must pass before the next independent trial begins. Failed conditions are archived and block subsequent trials.

## Host Protection Rules

- Never run broad `killall` or `pkill` commands.
- Explicitly exclude unrelated `Context_Aware_Bot` servers and any PIDs outside verified project-owned process groups.
- Persistent `thar_desert` world stays running between trials (only one explicitly authorized maintenance restart performed in Task 67 M1).
