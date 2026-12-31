# Safety Integration (`GeofenceSupervisor` + `apf_controller`)

- `poseAllowedInMap(..., bool inward_only)` strictly rejects outward motion even with positive margin when `inward_only=true` (`P12_InwardOnlyRejectsOutwardEvenWithPositiveMargin`).
- `gdec.max_allowed_speed_mps` enforced directly on final `linear_vel` preserving Ackermann curvature `ω = v tan(δ) / L`.
- Measured speed-cap violations across all 17 Task 54 sessions: **`0`**.
- Measured `fuser/correction_diag` schema fix: real nonzero `trn_applied_jump_m` logged live in `trn_diagnostic_validation.csv`.
- Fault containment suite (`fault_containment.csv`): `13/13` PASS.
