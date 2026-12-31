# Task 57 — Terrain-Aware SBLP Physical Traversability, False-Arrival Prevention & Sustained Patrol

- **Sessions evaluated:** `7`
- **Replay v16 pass:** `7/7`
- **Numerical consistency v2 pass:** `7/7`
- **Blank sensor coverage rows:** `0`

## Aggregates (Dev vs Held-Out `H1–H3`)

| Split | Variant | Sessions | Window (s) | Plan-3 % | Mov-3 % | Mov-0 (s) | Stoch Suc/Tot | <=2 m | <=1 m | >10 m | Path (m) | Mov (s) | GT-Ref Cov (m^2) | NW | Cross | EMCON |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | `t57_a5` | 1 | 600.0 | 10.8% | 6.8% | 234.4 | 8/15 | 7 | 1 | 0 | 194.8 | 534.6 | 2888 | 0 | 0 | 0 |
| heldout | `baseline` | 3 | 1800.0 | 31.0% | 11.1% | 910.8 | 24/48 | 16 | 4 | 0 | 520.0 | 1668.9 | 9208 | 8 | 0 | 0 |
| heldout | `t57_a5` | 3 | 1800.0 | 26.4% | 12.8% | 542.4 | 33/56 | 21 | 7 | 0 | 734.4 | 2133.5 | 11276 | 0 | 0 | 0 |

## Per-Session Simultaneous Activity

| Session | Window (s) | Plan-3 % | Mov-3 % | Mov-0 (s) | Cons Res (s) | Replay v16 |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `H1_baseline` | 600.0 | 48.3% | 5.5% | 241.4 | 0.000000 | PASS |
| `H1_t57_a5` | 600.0 | 44.2% | 38.4% | 9.0 | 0.000000 | PASS |
| `H2_baseline` | 600.0 | 36.9% | 23.3% | 201.4 | 0.000000 | PASS |
| `H2_t57_a5` | 600.0 | 12.4% | 0.0% | 526.5 | 0.000000 | PASS |
| `H3_baseline` | 600.0 | 7.8% | 4.6% | 468.0 | 0.000000 | PASS |
| `H3_t57_a5` | 600.0 | 22.6% | 0.0% | 6.8 | 0.000000 | PASS |
| `N3_t57_a5` | 600.0 | 10.8% | 6.8% | 234.4 | 0.000000 | PASS |
