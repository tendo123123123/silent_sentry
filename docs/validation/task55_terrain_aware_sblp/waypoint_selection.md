# TA-SBLP Waypoint Selection

Opt-in extension preserving exact original Lévy sampling (`l_min=8`, `l_max=80`, `levy_beta=1.8`, `turn_sigma=1.4`, `reorient=0.05`) and exact backward compatibility when disabled. Uses swept-footprint SAT intersection (fixes `P0.7` & `P0.8`), directional slope/roughness risk, Ackermann approach-arc + exit-fan scoring, softmax + `uniform_mix=0.10` selection with decoupled `select_rng`, and strict bounded candidate exhaustion (no unchecked centroid fallback).
