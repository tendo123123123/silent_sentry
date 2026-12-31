# Task 60 — Independent Task 59 P0 Audit (P0.1–P0.22)

Summary: **22 items** — CONFIRMED: 20, PARTIALLY CONFIRMED: 2.

| ID | Verdict | Supporting Evidence | Source |
|---|---|---|---|
| P0.1 | **CONFIRMED** | base={'tot': 55, 'suc': 35, 'le2': 31, 'le1': 9, 'path': 1082.592, 'mov_s': 3046.57, 'cov': 15564, 'le2_per_disp': 0.5636, 'le2_cond_suc': 0.8857}; cand={'tot': 78, 'suc': 56, 'le2': 41, 'le1': 15, 'path': 1224.656, 'mov_s': 3268.27, 'cov': 19252, 'le2_per_disp': 0.5256, 'le2_cond_suc': 0.7321} (cond_suc <=2m DROPPED 0.8857->0.7321; per_disp 0.5636->0.5256) | `mission_productivity.csv+sensor_coverage.csv` |
| P0.2 | **CONFIRMED** | alpha={'baseline': {'path': 216.334, 'cov': 2576, 'le2': 7}, 't59_a3': {'path': 541.458, 'cov': 8712, 'le2': 20}}; beta={'baseline': {'path': 555.438, 'cov': 8264, 'le2': 16}, 't59_a3': {'path': 282.931, 'cov': 4264, 'le2': 11}}; gamma={'baseline': {'path': 310.82, 'cov': 4724, 'le2': 8}, 't59_a3': {'path': 400.266, 'cov': 6276, 'le2': 10}}; beta_regressed=True | `mission_productivity.csv+sensor_coverage.csv` |
| P0.3 | **CONFIRMED** | T58(path=2.8367, mov=28.76, sh=519.87); T59(path=2.5515, mov=25.36, sh=540.55, rmse=0.6799, suc=0/3, rec=0/2) | `T58+T59 mission_productivity.csv` |
| P0.4 | **CONFIRMED** | sh_totals: base=820.65s cand=986.55s; J1_t59_a3/beta entered=1 sh_s=0.0 m_we=None tl_tail=[[317940.0, 'RECOVERING'], [317983.17, 'SAFE_HOLD'], [317998.1, 'TERMINATED']] | `mission_productivity.csv+J1_t59_a3/beta_trace.json` |
| P0.5 | **CONFIRMED** | J1_baseline window=598.99s (not 600.0); enrich loads full npz scans & all actions without clipping to [m_ws,m_we] (scan_clip_in_enrich=False) | `fleet_simultaneous_activity.csv+5bf0228:task59_runner.py` |
| P0.6 | **CONFIRMED** | actions_checked=152 pub_min_gt_pub_end_gt_1e-4=79 max_diff_m=0.00497 | `T59 raw pose.jsonl+trace.json` |
| P0.7 | **CONFIRMED** | total_probe_rows=54 prefix_FULL_OK_with_gt_path_0.0=18 (prefix subscribed Odometry instead of Pose; missing path must be null) | `actuation_probe_summary.csv+5bf0228:task59_actuation_probe.py` |
| P0.8 | **CONFIRMED** | gz topic -p mutates live js_bl_max in-place before _classify() runs=True; separates diagnostic from original response required | `5bf0228:task59_actuation_probe.py` |
| P0.9 | **PARTIALLY CONFIRMED** | process-scoped outbound pub failure CONFIRMED (0/2 in-proc recreate vs 4/4 fresh gz topic -p; 7/54 probe); exact NodeShared/multi-NIC mechanism INCONCLUSIVE without direct GZ_IP/strace/libgz-transport test; p^4 assumes unproven independence | `5bf0228:root_cause_analysis.md+actuation_probe_summary.csv` |
| P0.10 | **CONFIRMED** | task59_runner.py logs WARN and executes 'return owned' after exhausted preflight retries=True; does NOT block SBLP launch | `5bf0228:task59_runner.py:160-172` |
| P0.11 | **CONFIRMED** | preflight uses wall-clock 1.6s pulse, scalar max /vel/, steer range (max-min), no direction/synchrony/sim-time/clearance/post-pulse-rest gate | `5bf0228:task59_actuation_health.py` |
| P0.12 | **CONFIRMED** | asnap.drive_permitted referenced in emcon_system_interface.cpp=False; ACTUATION_FAULT does not clamp nonzero cmd_vel to 0 | `5bf0228:emcon_system_interface.cpp` |
| P0.13 | **CONFIRMED** | compiled_actuation_health_seq=COMMAND_PENDING,ACTUATION_SUSPECT,ACTUATION_FAULT,READY,RESPONDING (fault clears on zero cmd; negative vel returns RESPONDING) | `compiled actuation_health.hpp` |
| P0.14 | **CONFIRMED** | sum_bl_nonfinite_cmd=6669; pre_activation_nan_snapshots=56; post_activation_nf_increases=0 (100% pre-activation uninitialized command handles if 0) | `emcon_actuation_diagnostics.csv+controller.log` |
| P0.15 | **CONFIRMED** | _parse_emcon_diag_counters sets actual_vel_clamps_total=0 when no [EMCON_DIAG] match=True | `5bf0228:task59_runner.py` |
| P0.16 | **CONFIRMED** | rc=0 ok=True errors=[] on empty baseline + 0-byte npz with --require-sensor | `task59_replay_v18.py synthetic test` |
| P0.17 | **PARTIALLY CONFIRMED** | corrupt_cases_accepted_by_v18=0/5 [] | `task59_replay_v18.py synthetic corruption tests` |
| P0.18 | **CONFIRMED** | curved=(elig=True, sf=VERIFIED_INITIAL_ARC, obs=OBSERVED_FREE, risk=0.06); ctrl=(elig=False, obs=OBSERVED_OCCUPIED) | `evaluate_route() exact P0.18 counterexample` |
| P0.19 | **CONFIRMED** | behind_pt=(OBSERVED_FREE,VERIFIED_INITIAL_ARC); nan_pt=OBSERVED_FREE; empty=NO_RETURNS_OBSERVED | `evaluate_route() P0.19 probes` |
| P0.20 | **CONFIRMED** | fallback departure primitives (straight_2m, left_055, right_055, wide_target_arc) checked independently with NO endpoint-to-route connectivity check (connects_to_route=False) | `terrain_route_evaluator.py` |
| P0.21 | **CONFIRMED** | total_rec=19 succeeded=[('J2_t59_a3', 'beta', 'w013', 2.24163), ('J2_baseline', 'alpha', 'w005', 14.84364)] aborted_le2m=[('J1_t59_a3', 'alpha', 'w009', 1.95746), ('J2_baseline', 'gamma', 'w008', 0.94721)] | `recovery_results.csv` |
| P0.22 | **CONFIRMED** | regression_code_commit=5b2dc6a total=737; campaign_code_commit=f75838c; task59_integrity tests ARE included inside sim_test_supervisor (499 tests, so 25 tests NOT additional to 737) | `T59 regression_test_results.json+metrics.json` |
