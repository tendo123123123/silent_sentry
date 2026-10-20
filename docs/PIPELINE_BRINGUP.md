# Silent Sentry — Pipeline Bring-Up & Component Isolation

Purpose: bring the autonomy stack up **one layer at a time** and prove each
layer works before trusting the next. Use this instead of launching the whole
stack and guessing which component failed.

Golden rule: **do not proceed to the next layer until the current PASS GATE is
met.** Record pass/fail per layer. If a layer fails, fix only that layer.

Frames (REP-105): `map --(TRN)--> odom --(factor graph)--> base_footprint`.
TRN owns `map->odom`; there is no AMCL.

Launch order (each in its own sourced terminal):
1. `ros2 launch base_station_bringup world_only.launch.xml`
2. `ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha`
3. `ros2 launch ugv_localization terramechanic_localization.launch.py`
4. `ros2 launch bot_navigation nav2_trn.launch.py`
5. `ros2 launch sblp_planner sblp_nav2.launch.py use_sim_time:=true`
    
For isolation, launch only up to the layer under test.

---

## L0 — TF tree

Bring up: world + robot + localization (launches 1-3).

```bash
ros2 run tf2_tools view_frames
ros2 run tf2_ros tf2_echo map odom
ros2 run tf2_ros tf2_echo odom base_footprint
```

PASS GATE:
- Chain `map -> odom -> base_footprint` exists, single-rooted.
- `map->odom` updating (~3 Hz), `odom->base_footprint` (~50 Hz).
- No "Transform data too old" / no repeated extrapolation warnings.

Common failures: two disconnected trees (a stray `map->odom` publisher, e.g. an
AMCL or static publisher left running); stale TF (see the fuser std::cerr
starvation issue, TUNING.md 4b).

---

## L1 — TRN localization (in isolation, no Nav2)

Bring up: launches 1-3 only. Drive manually so motion is fully under your
control:

```bash
# Ackermann controller listens on /cmd_vel directly.
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r /cmd_vel:=/cmd_vel
```

Watch the odom_visualizer monitor window.

PASS GATE:
- ATE (top-right) stays BOUNDED over a 2-3 min drive (target < ~3 m), does not
  run away.
- Localized (blue) tracks Ground Truth (green) in shape and direction — NOT
  y-mirrored, not diverging.
- `/trn/match_quality` mostly > 0.65.

Key metric is ATE, NOT likelihood. High likelihood + rising ATE = confident
wrong lock (terrain aliasing). Do not tune TRN here unless this gate fails;
current baseline is ~3 m and passing.

Inspect:
```bash
ros2 topic hz /trn/global_correction
ros2 topic echo /trn/match_quality
```

---

## L2 — Terrain static layer orientation (the y-mirror question)

UNRESOLVED until confirmed here. See sblp_terrain.py docstring: the Nav2 static
layer may be vertically mirrored relative to the DEM TRN uses.

Bring up: launches 1-4. In RViz:
- Add Map/Costmap display on `/global_costmap/costmap`.
- Disable ALL costmap layers except `static_layer` (or inspect the raw map).
- Park the robot next to a clearly visible dune in Gazebo.

```bash
ros2 topic echo /ground_truth/pose --once      # true robot (x, y)
```

PASS GATE:
- The lethal (dark) cells coincide with the REAL dune the robot is beside.
- They are NOT at the y-mirror location (same x, y reflected about map centre
  y=0, since origin_y=-150 and height=300).

If MIRRORED: the fix is a one-time vertical flip of
`bot_navigation/maps/continuous_planner_map.pgm` (np.flipud) so map_server's
internal row-flip cancels; then re-verify. Do NOT "fix" it by aligning SBLP to
the broken map — that just makes both consumers wrong together.

---

## L3 — Obstacle detector

Bring up: launches 1-4. In RViz show `/scan/obstacles` (PointCloud2) and the
obstacle layer only. Drive slowly toward ONE bush/rock.

PASS GATE:
- Only real obstacles appear in `/scan/obstacles`; open sand is clean (no
  robot-fixed phantom blob — the z-datum fix should hold).
- The obstacle does NOT smear onto the robot's own footprint.
- Marks clear when you drive away (raytrace clearing works), but are NOT erased
  while approaching within `self_radius` (1.0 m) — that blind-zone erase was the
  collision cause; raytrace_min_range is 1.0 to prevent it.

Inspect:
```bash
ros2 topic hz /scan/obstacles
ros2 topic echo /trn/match_quality      # low conf raises tau via low_conf_relax
```

---

## L4 — Composite global costmap: is the START cell free? (current blocker)

The live loop fails with planner error **"Start occupied"** — the planner
rejects the robot's OWN cell as lethal, so every goal aborts in ~1 ms before any
search. This layer localises that.

Bring up: launches 1-4. RViz: show composite `/global_costmap/costmap` + the
RobotModel. Look at the robot's footprint cells at the moment it is stuck.

PASS GATE:
- Robot footprint cells are FREE (or graded, not lethal).

If the footprint cell is LETHAL, identify the source by toggling layers:
- Turns free when `static_layer` disabled  -> terrain map (go to L2, mirror /
  threshold).
- Turns free when `obstacle_layer` disabled -> the robot is on/against a real or
  phantom obstacle (go to L3).

Decision question (answer this first, it splits the fix):
- Robot is PHYSICALLY touching a bush  -> legitimate; needs a "clear footprint
  on Start-occupied" recovery or a reverse-out behaviour. The planner is right
  to refuse to start inside an obstacle.
- Robot is in OPEN sand but cell shows lethal -> costmap is lying; it's L2 or L3.

Manual probe of the composite cost under the robot:
```bash
ros2 topic echo /global_costmap/costmap --once   # inspect data near robot cell
```

---

## L5 — Global planner alone (bypass SBLP)

Bring up: launches 1-4. In RViz use the "Nav2 Goal" tool to send ONE goal to a
hand-picked OPEN cell ~10 m away.

PASS GATE:
- `planner_server` returns a path in < 1 s.
- No "Start occupied", no "no valid path found" for an obviously reachable goal.

Sanity constraints (see TUNING.md 11): goal within ~35 m (l_max) of the robot;
global inflation_radius 0.9 (>= 0.82 circumscribed); Reeds-Shepp, R_min 3.36.

---

## L6 — Controller alone

With the L5 path active:

PASS GATE:
- Robot follows the path, holds ~0.5 m/s, smooth arcs (R >= 3.36 m).
- No in-place-rotation freeze (`use_rotate_to_heading: false`).
- "detected collision ahead" fires only near REAL obstacles, not open sand, and
  the robot slows/stops rather than driving through.

```bash
ros2 topic echo /cmd_vel_nav        # controller output
ros2 topic echo /cmd_vel            # after velocity_smoother -> ackermann node
```

---

## L7 — SBLP patrol (full stack)

Only after L0-L6 pass. Bring up all five launches.

PASS GATE:
- `/sblp/current_waypoint` goals land within l_max of the robot AND on
  traversable terrain (gating on).
- Goals reach SUCCEEDED, not a wall of ABORTED/CANCELED.
- Robot patrols: SBLP goal -> Nav2 path -> drive -> avoid obstacles -> next
  waypoint, continuously.

```bash
ros2 topic echo /sblp/status
```

---

## Triage cheat-sheet

| Symptom | Most likely layer |
|---|---|
| `Start occupied` (instant abort) | L4 — robot cell lethal (real obstacle or L2/L3) |
| `no valid path found` (after ~5 s) | L5 — goal unreachable / l_max vs window / inflation |
| `detected collision ahead` loop | L3 over-marking or L6 collision horizon |
| ATE runs away | L1 — TRN (do NOT raise search radius; see 5fa3891) |
| Localized track y-mirrored vs GT | L2 — terrain / DEM orientation |
| `Transform data too old` | L0 — TF starvation (fuser std::cerr, TUNING.md 4b) |
| Robot backs into things | forward-LiDAR blind reverse; reverse_penalty / recovery |

## Notes

- Physics engine is now bullet-featherstone (confirmed in the GUI World panel).
  Treat the first full run as a fresh baseline; dartsim+ODE behaviour does not
  carry over.
- Change ONE parameter per run and record the metric (TUNING.md 10). Most of the
  regressions this project hit came from changing several levers at once against
  an unvalidated baseline.
