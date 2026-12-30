# Task 59 — Local Mobility & Initial Manoeuvre Feasibility (P5)

## Defect Reproduced (`P0.16`)

On the exact synthetic counterexample (`start=(0, -1), yaw=pi/2`, polygon `[(-30,-30),(30,-30),(30,0),(-30,0)]`, obstacle `(-4, -5)`, targets `L=10..17 m` east at `y=-1`):

- Under Task 58 default behavior (`reject_infeasible_initial_arc=False`), **8/8** candidates returned:
  - `eligible=True`, `reason="ok"`, `class="LOW_RISK"`, `risk=0.162`, `approach_feasible=False`, `start_feasibility="NO_FEASIBLE_INITIAL_ARC"`.
- Passing an empty obstacle list `local_obs_points_world=[]` returned `local_obs_status="OBSERVED_FREE"` and `start_feasibility="VERIFIED_INITIAL_ARC"` (`P0.17`).

## Opt-In Correction (`t59_a3`)

Added opt-in parameter `reject_infeasible_initial_arc` (default `false` in `RouteEvalConfig`, `SBLPConfig`, `sblp_goal_generator.py`, and `sblp_nav2.launch.py` so historical Task 58 configs remain bit-for-bit reproducible):

1. When `target_arc` fails polygon containment or swept-footprint terrain checks, evaluates 4 bounded Ackermann-compatible fallback departure primitives (`straight_2m`, `wide_target_arc` at `1.5 * R_min`, `left_055`, `right_055`).
2. Records every primitive result (`name`, `ok`, `clearance_m`) in `departure_primitives`.
3. If **no** tested departure primitive succeeds, rejects cleanly with:
   `eligible=False`, `reason="NO_FEASIBLE_TESTED_DEPARTURE"`, `class="INFEASIBLE"`, `risk=1.0`, `start_feasibility="NO_FEASIBLE_TESTED_DEPARTURE"`.
4. When `reject_infeasible_initial_arc=True` and `local_obs_points_world == []`, labels obstacle status `NO_RETURNS_OBSERVED` and `start_feasibility="INSUFFICIENT_SENSOR_EVIDENCE"` instead of `OBSERVED_FREE`.

Verified by unit test `test_24_p5_strict_initial_departure_rejects_p016_counterexample` (`8/8` rejected cleanly).
