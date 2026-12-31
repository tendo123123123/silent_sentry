# Task 56 — Terrain-Aware SBLP Reliability, Local Mobility Awareness & Sustained Physical Patrol

- **Sessions evaluated:** `10`
- **Replay v15 pass:** `9/10`
- **Numerical cross-file consistency pass:** `10/10`
- **Candidate archival:** `3717/3717` proposals archived (`missing=0`, `truncated=0`)
- **Risk ROC-AUC (`ABORTED` vs `SUCCEEDED`):** `0.7663`
- **Large arrival outliers (`>10 m`):** `4`

## Fleet Simultaneous Activity (Planner-State vs True Physical Movement)

| Session | Window (s) | Plan-3 (s / %) | Phys-Move-3 (s / %) | Replay v15 |
| --- | ---: | ---: | ---: | :---: |
| `N1_baseline` | 600.0 | 108.3 (18.1%) | 81.1 (13.5%) | PASS |
| `N1_t56_a6` | 600.0 | 154.8 (25.8%) | 29.4 (4.9%) | PASS |
| `N2_baseline` | 600.0 | 375.9 (62.6%) | 165.3 (27.6%) | FAIL |
| `N2_t56_a6` | 600.0 | 192.8 (32.1%) | 137.9 (23.0%) | PASS |
| `N3_baseline` | 600.0 | 52.0 (8.7%) | 27.1 (4.5%) | PASS |
| `N3_t56_a6` | 600.0 | 446.0 (74.3%) | 176.0 (29.3%) | PASS |
| `W3_baseline` | 600.0 | 316.4 (52.7%) | 190.6 (31.8%) | PASS |
| `W3_t56_a6` | 600.0 | 190.2 (31.7%) | 42.6 (7.1%) | PASS |
| `W5_baseline` | 1200.0 | 287.3 (23.9%) | 207.6 (17.3%) | PASS |
| `W5_t56_a6` | 1200.0 | 280.2 (23.4%) | 57.2 (4.8%) | PASS |

## Matched & Unseen Aggregates

| Split | Variant | Sessions | Window (s) | Plan-3 % | Mov-3 % | Stoch Suc / Total | <=2 m | NW Events | Path (m) | Crossings | EMCON Faults |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched W | `baseline` | 2 | 1800.0 | 33.5% | 22.1% | 26/41 | 18 | 8 | 618.4 | 0 | 0 |
| Matched W | `t56_a6` | 2 | 1800.0 | 26.1% | 5.5% | 56/72 | 44 | 0 | 976.1 | 0 | 0 |
| Unseen N | `baseline` | 3 | 1800.0 | 29.8% | 15.2% | 44/62 | 32 | 16 | 1025.4 | 0 | 0 |
| Unseen N | `t56_a6` | 3 | 1800.0 | 44.1% | 19.1% | 43/70 | 29 | 208 | 817.5 | 0 | 0 |

## Reproduction

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
python3 tools/sim_test_supervisor/run_task56_regressions.py
python3 tools/sim_test_supervisor/task56_validate_terrain.py
python3 tools/sim_test_supervisor/task56_p4_reciprocal.py
python3 tools/sim_test_supervisor/task56_runner.py --specs W5:baseline:1200,W5:t56_a6:1200,W3:baseline:600,W3:t56_a6:600
python3 tools/sim_test_supervisor/task56_report.py
```
