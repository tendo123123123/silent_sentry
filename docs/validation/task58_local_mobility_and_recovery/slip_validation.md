# Task 58 Straight-Line Slip Validation (`P5`)

- `StraightLineSlipDetector` remained **strictly shadow-mode only** (zero active estimator or navigation intervention).
- Key Task 58 discovery: the `zero_motion_run` cases (`H2_t57_a5/beta`, `H3_t57_a5/beta`, `J1_t58_a5/beta`, `J2_t58_a5/alpha`) are **NOT wheel spin** (`max_wheel <= 0.0001 rad/s`, whereas wheel spin in `C06`/`C07` shows `slip_proxy = 0.99-1.00` with rotating rear wheels). They are upstream command-delivery / actuator drops (`emcon_clamps = 0`, `ackermann_twist_controller` logging nonzero `CMD: linear=0.25..0.46`).
- Live shadow-mode slip validation on `C06`/`C07`/`H1 Alpha` remains deferred to a dedicated follow-up with independent LiDAR scan-to-scan displacement estimation.
