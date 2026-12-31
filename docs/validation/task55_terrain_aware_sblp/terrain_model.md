# Terrain Feature & Traversability Model

Implemented in `terrain_features.py`, `terrain_traversability.py`, and `terrain_route_evaluator.py`. Synthetic validation: `11/11 PASS` (`terrain_feature_validation.csv`). Whole-map (`270,000 m²`): `202,558 m²` nominally traversable (`occ<=0.80`), `181,095 m²` footprint-accessible (`clearance>=0.81 m`), `178,028 m²` spawn-connected (`22` components).
