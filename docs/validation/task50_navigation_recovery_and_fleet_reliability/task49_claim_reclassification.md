# Task 49 Claim Reclassification (Independent Task 50 P0 Audit)

Baseline audited: `a1afd566fc0728ca2951ad753a4957b2b7ebc16a` (Task 49 M3).
All historical Task 49 files remain unmodified.

| Historical Claim | Task 50 Audit Verdict | Reclassified Statement |
|---|---|---|
| Independent async 3-robot SBLP operation (262 waypoints) | **CONFIRMED** | Valid demonstration of asynchronous waypoint generation across 3 disjoint regions, but severely degraded by unbounded abort loops (`160/262` aborts). |
| D1 Beta executed 67 waypoints | **REFUTED (off-by-one)** | `navigation_action_results.csv` and `waypoint_generation.csv` both contain **68** Beta actions (`3 SUCCEEDED, 64 ABORTED, 1 CANCELED` w068). |
| E5 valid geofence update tested live | **REFUTED (schema mismatch)** | Sender passed unsupported key `polygon_vertices`; Alpha stayed at `polygon_version = 0`. |
| E6 invalid polygon geometry rejected live | **REFUTED (wrong rejection path)** | Rejected for unsupported key `polygon_vertices`, never reaching `< 3 vertices` validation. |
| Group E watchdog healthy (`all_ok = True`) | **REFUTED (zero evidence)** | `watchdog_results.csv` recorded `0` samples in Group E; reclassified as `NOT_OBSERVED`. |
| Watchdog caught 6 stuck robots | **PARTIALLY CONFIRMED** | 2/6 (`A2/alpha`, `C2/alpha`) were TRUE_POSITIVE no-progress stalls; 4/6 (`B2/beta`, `C3/alpha`, `D1/alpha`, `D1/beta`) were FALSE_POSITIVE short-window reversal triggers. None were enforced. |
| Zero inter-robot footprint overlap | **PARTIALLY CONFIRMED (masked)** | Disjoint region masks guaranteed `in_region_overlap_m2 = 0` by construction; Task 50 reports unrestricted and out-of-region overlap separately. |
| D1 423 m² coverage (2.456%) | **CONFIRMED (footprint raster only)** | Physical collision-footprint raster coverage at `1.0 m` (`0.5 m`: `427.25 m²`, `0.25 m`: `427.50 m²`). Not sensor-observed coverage. |
| Live Replay v8 verification | **CONFIRMED (0/10 OK)** | All 10 live campaigns failed strict replay due to snapshot-race duration mismatch, two short post-stop windows (`D1/gamma`, `E/beta`), missing Group E watchdog samples, unresolved `E_gamma_restored_seed2026_w001`, and `E3` clock freeze. |
| Root cause of all 160 aborts | **CONFIRMED (new finding)** | 100% of aborts originated from `APF: no clear forward or permitted reverse arc`, triggering `ackermann_to_bt.xml` `Wait(3.0 s)` + retry (~`4.17 s` cycle), followed by unconditional SBLP redispatch. Beta hit a natural tree/slope cluster (`15_-_Default`, `14_-_Bark`, `slope=12.97°`, `pgm_min=0`) in B2, C2, and D1; Gamma crept into a `wild_rooibos_bush` shrub (`min_d=0.634 m`) in C2. |
