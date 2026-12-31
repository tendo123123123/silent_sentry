# Task 58 Local Mobility Assessment & Swept Arc Containment (`P2`/`P3`)

- Separates `start_feasibility` (`VERIFIED_INITIAL_ARC`, `POSSIBLE_WITH_UNCERTAINTY`, `NO_FEASIBLE_INITIAL_ARC`, `INSUFFICIENT_SENSOR_EVIDENCE`), `route_feasibility`, and `terminal_exit_feasibility` (`EXIT_AVAILABLE`, `EXIT_BLOCKED`).
- `_arc_swept_ok()` now enforces FULL rotated footprint polygon containment at every fine intermediate step (`step angle <= 0.08 rad`, `chord <= 0.35 m`) and chord midpoint — closing Task 57 `P0.12` (`y_mid = +0.1096 m > 0.0` rejected, `exit_feasible_count = 0`).
- `NoValidWaypoint` attaches `.proposals` and `.reasons`, logged directly to `candidate_log_path` as `EXHAUSTED_POOL` (closing Task 57 `P0.17`).
