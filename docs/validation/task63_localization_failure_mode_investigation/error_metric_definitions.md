# Task 63 — Error Metric Definitions

To prevent conflating incompatible quantities, Task 63 strictly separates:

1. **Positive-only error accumulation (`Σ max(0, Δe_i)`):** Sum of positive increases in Euclidean map-frame position error across intervals (e.g., `J3_t60_a3/gamma` moving intervals: **`14.2537 m`**). Measures gross error growth ignoring partial corrections.
2. **Signed error accumulation (`Σ Δe_i`):** Net change across intervals (e.g., `J3_t60_a3/gamma` moving intervals: **`10.4280 m`**). Reflects cancellation when TRN reduces error mid-run.
3. **Absolute error variation (`Σ |Δe_i|`):** Total volatility regardless of sign.
4. **Endpoint error:** Euclidean distance between estimated and GT position at the exact end of an action or interval.
5. **Maximum sustained error:** Peak Euclidean error observed over a contiguous valid observation window.
6. **Moving-only RMSE:** Root-mean-square error computed strictly over observations with valid neighbor brackets whose 1 s GT displacement exceeds `0.05 m`.
7. **Stationary-only RMSE:** Root-mean-square error computed strictly over observations with valid neighbor brackets whose 1 s GT displacement is `<= 0.05 m`.
8. **Unknown measurement duration:** Observations with missing or gapped neighbor brackets (`> 1.5 s`), **never** pooled into stationary or moving metrics.
9. **Wheel-motion peak vs sustained duration:** Peak `|ω|` records single-sample spikes; `wheel_spin_dur_gt03_s` integrates contiguous time with `|ω| > 0.3 rad/s` and `dt <= 0.5 s` within the **same** interval.
10. **Physical-rest phases:**
    - *Initial physical rest observed:* contiguous post-stop segment meets excursion (`<= 0.05 m`), yaw (`<= 0.05 rad`), wheel (`<= 0.05 rad/s`), sample (`>= 3`), and duration (`>= 0.5 s`) bounds.
    - *Continued stationarity verified:* no subsequent pose/wheel violation anywhere in the remaining recording.
    - *Later movement observed:* subsequent yaw/position/wheel excursion exceeds threshold.
    - *Later telemetry unavailable:* contiguous segment ends before recording end (`had_later_wheel_gap=1`).
    - *Insufficient overlapping evidence:* missing yaw, single sample, or non-overlapping pose/wheel windows.
