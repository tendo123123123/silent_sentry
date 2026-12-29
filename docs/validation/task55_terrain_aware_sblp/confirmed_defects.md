# Confirmed Defects & Status

- `P0.4` unclipped per-robot mission windows → **FIXED** (`task55_runner.py` clips strictly to `[m_ws, m_we]`).
- `P0.5` string-key recovery deduplication → **FIXED** (`numeric_recovery_diversity()`).
- `P0.6` list-index recovery pairing → **FIXED** (`associate_recovery_lifecycle()` keyed by UUID/`wp_id`).
- `P0.7` centerline-only terrain footprint blind spot → **FIXED** (exact SAT swept-footprint intersection).
- `P0.8` diagonal discrete sampling miss → **FIXED** (exact SAT polygon-cell supercover).
- `P0.9` `<=0.80` vs `<0.80` (`285` cells at `px==51`) → documented explicitly.
