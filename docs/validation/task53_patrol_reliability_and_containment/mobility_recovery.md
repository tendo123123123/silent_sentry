# Task 53 — Mobility Recovery & F2 Factorial (P3)

- Root cause of Task 52 `F2_beta_full_cand` `18.07 s` regression: `curved_reverse` chose `arc_k=+0.2976` (`+15 deg`), backing into a tight pocket with `min_obs=0.756 m` (`69` `no_clear_arc` rejections).
- Executed randomized `F2` factorial (`A=curved_reverse`, `B=short_escape_arcs`, `C=recovery_sm`).
- Implemented collision-checked recent-free-corridor retracing recovery in `sblp_goal_generator.py`.
- Task 53 recovery totals: `36` attempts, `0` succeeded, `36` failed, `18` `SAFE_HOLD`.
