# Task 58 Independent P0 Audit (Task 59 M1)

Audited against pinned commit `b76f4d3624cb74eacd22078ef71f10b54b93899f` using immutable `git show` blobs and retained raw recordings.

| ID | Verdict | Summary |
| --- | :---: | --- |
| `P0.1` | **CONFIRMED** | baseline={'path_m': 880.42, 'mov_s': 2582.1, 'le2m': 21, 'cov': 13068.0, 'mov3': 400.21, 'mov0': 190.23} t58_a5={'path_m': 784.01, 'mov_s': 2087.08, 'le2m': 26, 'cov': 10400.0, 'mo |
| `P0.2` | **CONFIRMED** | {"H2_t57_a5/beta": {"n_cmd": 9706, "max_wheel_rad_s": 9e-05, "n_wm": 30783}, "H3_t57_a5/beta": {"n_cmd": 9698, "max_wheel_rad_s": 9e-05, "n_wm": 35623}, "J1_t58_a5/beta": {"n_cmd": |
| `P0.3` | **CONFIRMED** | invalid_pub_continue=True publish_ret_ignored=True write_always_ok=True nan_skipped=True isfinite_missing=True |
| `P0.4` | **CONFIRMED** | derived_from_log_count=True (5s throttle masks exact per-cycle clamp count) |
| `P0.5` | **CONFIRMED** | empty_to_zero=True |
| `P0.6` | **CONFIRMED** | baseline=1182.12s t58_a5=1895.36s |
| `P0.7` | **CONFIRMED** | committed_blobs={'cf0e696': '589a87b433bc316e76118f0f44907343722bc238', 'd3e5758': '589a87b433bc316e76118f0f44907343722bc238', '516f371': '589a87b433bc316e76118f0f44907343722bc238' |
| `P0.8` | **CONFIRMED** | Uncommitted WT task57_replay_v16.py accepted BOTH 0..N-1 and 1..N, allowing local v17 to pass 54/54 while committed blob 589a87b4 rejected [1..N]! |
| `P0.9` | **CONFIRMED** | accepts_either_formula=True skips_if_lambda_missing=True |
| `P0.10` | **CONFIRMED** | same_loop=True |
| `P0.11` | **CONFIRMED** | reads_cached_summary=True |
| `P0.12` | **CONFIRMED** | unresolved=[{'wp_id': 'J3_baseline_gamma_seed4813_w001', 'status': 'REJECTED', 'dispatch_s': 307753.0}] (Nav2 REJECTED at dispatch, NOT stuck!) |
| `P0.13` | **CONFIRMED** | scans_unclipped=True actions_unclipped=True mov_clipped=True |
| `P0.14` | **CONFIRMED** | J3 le2m: 5->11; MOV_3: 198.99s->27.62s; all 3 J3_t58_a5 entered SAFE_HOLD |
| `P0.15` | **CONFIRMED** | total_cand_rec=10 actuation_unavail=4 (['J1_t58_a5_beta_seed4111_w004', 'J1_t58_a5_beta_seed4111_w005', 'J2_t58_a5_alpha_seed4327_w004', 'J2_t58_a5_alpha_seed4327_w005']) remaining |
| `P0.16` | **CONFIRMED** | all_8_eligible_low_risk_0.162_no_feasible_initial_arc=True |
| `P0.17` | **CONFIRMED** | empty_list_status=OBSERVED_FREE |
| `P0.18` | **CONFIRMED** | combines_abort_and_gt2m=True |
