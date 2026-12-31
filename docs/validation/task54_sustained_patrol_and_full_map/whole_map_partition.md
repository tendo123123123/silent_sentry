# Whole-Map Static Three-Fixed-Region Partition

- Global map: `900 × 300 m = 270,000 m²` (`X ∈ [-450, 450]`, `Y ∈ [-150, 150]`).
- `alpha` (West): `X ∈ [-450, -150]`, `90,000 m²`, spawn `(-335, 0)`.
- `beta` (Center): `X ∈ [-150, 150]`, `90,000 m²`, spawn `(5, 0)`.
- `gamma` (East): `X ∈ [150, 450]`, `90,000 m²`, spawn `(300, 5)`.
- Shared vertical borders at `X = -150.0 m` (`A|B`) and `X = +150.0 m` (`B|C`).
- Whole-map outcomes (`W0–W5`): `45/117 (38.5%)`, crossings `0` (max excursion `0.0000 m`).
- Zero dynamic/auction/RL territory allocation.
