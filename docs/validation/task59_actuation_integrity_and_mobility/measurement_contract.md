# Task 59 — Measurement Contract & Replay v18

## Fixes Over Task 58 (`Measurement v3` / `Replay v17`)

1. **Standalone `task59_replay_v18.py` (zero `task57_replay_v16.py` dependency):**
   - Uses a single canonical **1-based** draw-ID sequence `[1..draws_used]`.
   - Recomputes selection probabilities using the **exact configured formula** (`risk_lambda`, `uniform_mix`, and explicit `length_conditioned` boolean required; refuses silent fallback to either plain or length-conditioned softmax).
   - Counts expected dispatches **independently** from `trace.json` action records (catches deleted or duplicated dispatch records).
2. **Missing wheel telemetry (`task59_measurement.py`):**
   - `max_wheel_speed_or_none()` returns `None` when `wheel_mag_hist` is empty (never conflates missing telemetry with `0.0 rad/s`).
3. **Action status separation:**
   - `classify_action_status_counts()` counts `REJECTED` separately from `UNRESOLVED` (fixing Task 58 `J3_baseline/gamma` `w001`, which was immediately `REJECTED` by Nav2).
4. **Per-cycle EMCON counters:**
   - `task59_runner.py` parses `[EMCON_DIAG]` counters (`actual_vel_clamps`, `skipped_invalid_pub`, `failed_publish`, `nonfinite_cmd_rejected`, `readvertise_count`, `pub_node_recreate_count`) instead of throttled 5 s warning strings.
5. **Reserved held-out seeds:**
   - `task59_runner.py` explicitly rejects `J4` (`4931/5003/5101`) and `J5` (`5209/5303/5413`) before touching Gazebo.
6. **Zero-motion cause taxonomy:**
   - `TELEMETRY_UNAVAILABLE`, `EMCON_CLAMP_ACTIVE`, `ACTUATION_DROP_SUSPECTED`, `WHEEL_SPIN_OR_BLOCKED`, `NORMAL_MOTION`, `COMMAND_IDLE`.
