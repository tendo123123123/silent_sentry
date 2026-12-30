# Task 58 Recovery Anchor & EMCON Diagnostics (`P4`)

- Closes Task 57 `P0.9`: `SBLPSessionManager.request_exhaustion_recovery(reason, sim_t_s, *, anchor_xy=None)` requires and records an explicit finite failure anchor when starting a fresh exhaustion-recovery episode. Verified via `test_p09_exhaustion_recovery_anchor_succeeds` (`(0,0) -> (4,0)` transitions cleanly to `RECOVERY_SUCCEEDED` and back to `ACTIVE`).
- Adds throttled `EMCON` velocity-clamp diagnostics and recovery-to-healthy logging in `emcon_system_interface.cpp` so any silent zero-wheel hold (such as Task 57 `H2/H3 Beta` `max_wheel = 0.000090 rad/s`) immediately reports exact `fault_reason`, `ever_valid`, and `valid_msgs`.
