# Task 40 Limitations

- The combined GLB collision mesh does not expose plant-specific contact names; physical contact attribution distinguishes direct proximity/immobilization from inconclusive plant identity.
- `NavSat` publisher leakage occurs inside upstream Gazebo Harmonic on entity removal; we do not modify system Gazebo plugins. Production localization uses `use_mag:=False` and does not consume `/alpha/navsat`.
- `use_acquisition_time_tf` remains `false` by default pending multi-route closed-loop regression beyond this bounded single-robot suite.
- Ground truth remained strictly evaluation-only (and simulation safety watchdog).
