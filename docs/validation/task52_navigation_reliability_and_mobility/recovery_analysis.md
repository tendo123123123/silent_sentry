# Task 52 — Recovery Ablation & Analysis (P4/P5)

Controlled one-factor-at-a-time ablations on `F2_beta_close` proved:
- `F2_beta_base_m06` (`margin=0.6`, no reverse/escape): `2 SUCCEEDED, 0 ABORTED`.
- `F2_beta_margin_m10` (`margin=1.0`, no reverse/escape): `2 SUCCEEDED, 0 ABORTED` (rules out margin increase).
- `F2_beta_full_cand` (curved reverse + short escape + recovery): `0 SUCCEEDED, 5 ABORTED, SAFE_HOLD`.
Therefore, `enable_curved_reverse` / `enable_short_escape_arcs` caused the F2 regression by reversing into a rear obstruction before `no_clear_arc` fired (now directly captured by `emit_reject_diag`).
