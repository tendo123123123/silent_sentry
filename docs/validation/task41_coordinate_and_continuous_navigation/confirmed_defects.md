# Task 41 Confirmed Defects

1. **Non-origin global DEM coordinate bug (fixed in `b07ebb9`):** `SE3FuserCore::initialize_graph()` and `FuserNode` hardcoded `(0,0,0,0)`, causing all non-origin spawns to query the origin DEM patch. Fixing it eliminated **54.5%–97.8%** of median `/scan/obstacles` returns on non-origin spawns (`A3`: 2329→165 with `minR` 0.739→16.135 m, `B1`: 1197.5→26, `B2`: 1609→92, `B4`: 1828→172, `B6`: 982→51), while origin `A1/A2` stayed within ±7%.
2. **Simplified Task 40 runner bypassed `verify_sustained_stop()` & `SimulationWatchdogV3`:** Restored in `task41_campaign.py` (4 individual wheels, `0.05 rad/s`, `>=1.0 s` simultaneous wheel+chassis window, independent of action status).
3. **Task 40 `run_guarded_motion_gate()` published commands during check:** Separated pure `check_motion_permission()` (zero commands published).
4. **Task 40 `NavEvalNode` created `/cmd_vel` publisher during observation:** Replaced with `ReadOnlyNavObserver` + separate `_emergency_zero_burst()`.
5. **Task 40 Group B straight goals were proximity-only:** Excess path lengths were `0.006–0.063 m`.
