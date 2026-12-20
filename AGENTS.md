# Silent Sentry simulation & Git workflow rules

## Permanent simulation ownership

The agent independently manages the full Gazebo Harmonic and ROS 2 Jazzy simulation lifecycle (headless by default). Do not ask the user to start the world manually.

Environment:
- Workspace: `/home/sailesh/silent_sentry`
- ROS 2 Jazzy · Gazebo Harmonic · Bullet-Featherstone physics
- World: `thar_desert` · Robot: `alpha` · Default mode: headless

Source in every session:

```bash
cd /home/sailesh/silent_sentry
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

### Lifecycle

1. **Check/start world:** Inspect processes and `gz topic -e -t /world/thar_desert/stats`. Reuse if running and healthy (do not duplicate or restart). If absent, start persistently in the background:
   ```bash
   ros2 launch base_station_bringup world_only.launch.xml
   ```
2. **Wait for readiness:** Monitor `/world/thar_desert/stats` with bounded timeouts; confirm sim time advances, physics iterations advance, world is unpaused, and services respond before spawning `alpha`.
3. **Check existing robot:** Clean up stale project-owned robot/localization/nav processes and despawn any leftover `alpha`.
4. **Spawn robot & stacks (only what the experiment requires):**
   ```bash
   ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha
   ros2 launch ugv_localization terramechanic_localization.launch.py bot_name:=alpha use_sim_time:=true
   ros2 launch bot_navigation nav2_trn.launch.py use_sim_time:=true
   ros2 launch sblp_planner sblp_nav2.launch.py use_sim_time:=true   # skip for stationary tests
   ```
5. **Cleanup after each experiment:** Stop owned processes in reverse order (SBLP/goal client → nav → localization → robot → recorders/monitors) via graceful `SIGINT` on specific owned process groups only. Despawn `alpha`:
   ```bash
   gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "alpha" type: MODEL'
   ```
   Confirm `data: true` and re-check world stats. **Never stop the Gazebo world** — leave it running after every experiment and task. Never run broad kills (`pkill -9 ruby`, `killall gz`, `pkill -f ros2`, `killall python3`).

## Permanent validation artifacts rule

After every experimental task, commit and push compact validation artifacts under `docs/validation/taskXX_<experiment_name>/` to `origin`:
- Include: generated plots (PNG/PDF), `metrics.json`, compact summary CSVs, experiment `README.md`, relevant configs/parameters, and reproduction commands.
- Exclude: large raw ROS bags, large JSONL recordings, build artifacts/caches, machine-specific absolute paths, and credentials.
- Verify uploaded artifacts are accessible on GitHub and return direct GitHub links to every generated plot and numerical summary.

## Permanent Git workflow

- Dev fork (`origin`): `https://github.com/tendo123123123/silent_sentry`
- Upstream (`upstream`): `https://github.com/yenode/silent_sentry`

After every completed task: run relevant tests, review changes, stage only task-related files (preserve unrelated `gz.rviz`), create a conventional commit, push to `origin` (never force-push, never push to `upstream`, never open PRs automatically), verify remote HEAD matches local HEAD, and return the commit hash + GitHub link.
