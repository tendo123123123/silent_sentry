# Task 60 P5 — Independent `J3/beta` (seed `4721`) Failure Reconstruction

## Summary

Both `T58 J3_t58_a5/beta` and `T59 J3_t59_a3/beta` reproduced the **exact same
physical trap** driven by an **unmapped live LiDAR obstacle**, NOT by static
DEM lethal cost and NOT by an actuation failure.

| Metric | `T58 J3_t58_a5/beta` | `T59 J3_t59_a3/beta` | `T59 J3_baseline/beta` |
|---|---:|---:|---:|
| Spawn `(x, y, yaw)` | `(5.000, 0.000, 0.000)` | `(5.000, 0.000, 0.000)` | `(5.000, 0.000, 0.000)` |
| Final GT `(x, y)` | `(7.614, 1.080)` | `(7.611, 1.026)` | `(-10.522, -11.771)` |
| GT Path Length | `2.8994 m` | `2.8671 m` | `83.5471 m` |
| `w001` Goal `(x, y)` | `(8.66, 10.50)` (`ta_levy_flight`) | `(8.48, 10.65)` (`ta_levy_flight`) | `(29.17, -16.65)` (`levy_flight`) |
| `w001` Terminal | `ABORTED` (`map_d=10.22 m`) | `ABORTED` (`map_d=10.47 m`) | `SUCCEEDED` (`map_d=1.99 m`) |
| Subsequent Zero-Progress Aborts | `w002..w005` (4/4 in ~4 s) | `w002..w005` (4/4 in ~4 s) | `w005..w008` (4/4 in ~4 s) |
| APF `no_clear_arc` ticks | `156 / 214` | `117 / 168` | `119 / 601` |
| First `no_clear_arc` `min_obs_dist_m` | `0.622 m` (`obs_count=25`) | `0.668 m` (`obs_count=22`) | — |
| Static DEM cost at trap | `0.1098` (`dtl=13.5 m`) | `0.1098` (`dtl=13.5 m`) | `0.1765` (`dtl=2.5 m`) |
| Recovery outcome | `0/2` (`recovery_diverse_radial`) | `0/2` (`recovery_diverse_radial`) | `0/2` (`recovery_corridor_retrace`) |
| Terminal state | `SAFE_HOLD` (`recovery_attempts_exhausted`) | `SAFE_HOLD` (`recovery_attempts_exhausted`) | `SAFE_HOLD` (`recovery_attempts_exhausted`) |

Full per-waypoint records are in `beta_failure_reconstruction.csv`.

## Root-Cause Mechanism

1. **Static terrain is benign at the trap site.** At `(7.61, 1.08)`:
   `cost = 0.1098`, `dist_to_lethal_m = 13.5 m`, `slope_mag_deg = 9.88°`,
   `roughness_3m = 0.0041 m`, `traversable = 1.0`.
2. **Unmapped natural obstacle encountered during `w001`.** Both `ta_levy_flight`
   runs headed north toward `(8.5–8.7, 10.5–10.6)`. APF repulsive forces rose to
   `f_rep = [2.41, -6.85]` (T58) / `[2.52, -5.53]` (T59) as `arc_clearance_m`
   collapsed to `0.004–0.029 m` and `min_obs_dist_m` reached `0.622–0.668 m`.
3. **Why `T59 J3_baseline/beta` initially traveled `83.55 m`.** Its unseeded
   heading sent `w001` southeast `(29.17, -16.65)` instead of north, bypassing
   that obstacle cluster for three waypoints before later encountering a
   separate `no_clear_arc` trap at `(-9.33, -10.86)` (`119` `no_clear_arc`
   ticks).
4. **Why both `ta_t58`/`t59` AND `baseline` recoveries failed `0/2`.** Once in
   a live `no_clear_arc` pocket, `SBLP`'s `_select_recovery_waypoint()` checked
   only static costmap/geofence straight segments. It did **not** sample live
   local obstacle points along **curved Ackermann departure primitives** (nor
   check curved-reverse clearance), so `w004`/`w005` (`4.0 m` radial) and
   `w007`/`w008` (`3.6–6.2 m` corridor retrace) aborted immediately with zero
   displacement.

## Engineering Implications for P6 and P7

- **P6 (`enable_manoeuvre_aware_departure`):** Check live local obstacle points
  along the **actual swept footprint of every curved departure primitive**
  (straight, left/right forward arcs at `R_min` and `1.5*R_min`, and curved
  reverse only where authorized and sensor-supported). Fix `P0.18`/`P0.19`/`P0.20`
  (curved-obstacle miss, behind/NaN/empty returning `OBSERVED_FREE`, missing
  endpoint-to-route connectivity).
- **P7 (Sensor-supported recovery):** Score/filter recovery waypoints using
  live local obstacle clearance along curved departure primitives and prefer
  recently traversed clear corridors over blind radial guesses; preserve
  bounded attempt counts and `SAFE_HOLD`.
