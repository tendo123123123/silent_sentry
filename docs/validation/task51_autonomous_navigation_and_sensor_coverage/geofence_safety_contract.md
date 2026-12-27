# Task 51 — Geofence Safety Contract

## Defects Closed in Task 51 M1
- **P0.6 (Lambda lifetime):** `APFController` previously risked dangling-reference captures inside the geofence transform/containment lambda. Replaced with strict by-value capture (`APFTest.GeofenceByValueTransformDeterminism`).
- **P0.7 (Fail-open on missing polygon/TF):** Missing geofence polygons or TF exceptions previously could fall through silently. Production now fails closed, returning zero-velocity `NoValidControl` (`APFTest.GeofenceFailClosedOnMissingPolygonOrTF`).
- **P0.9 (Concave-polygon completeness):** Corner-only containment checks miss segments crossing concave notches. Replaced with exact edge-crossing and vertex-inside checks (`footprintContainedExact` + `segmentsIntersect`).
- **P0.10 (Arc sampling density):** Tightened `arcAllowed` evaluation step to `0.10 m`.
- **P0.8 (No recovery bypass):** Recovery waypoints must obey the identical active geofence contract as ordinary Lévy waypoints.

## Uncertainty-Aware Dynamic Margin (P4.2)
Effective boundary margin expands monotonically with transform age while keeping nominal interior navigation unobstructed:

`eff_margin = clamp(geofence_margin_m + 0.06 + geofence_uncertainty_gain * tf_age_s, geofence_margin_m, geofence_max_margin_m)`

Configured defaults for Task 51 campaigns:
- `geofence_margin_m = 1.0 m` (up from `0.6 m` in Task 50)
- `0.06 m` chord-sagitta safety term
- `geofence_uncertainty_gain = 0.5 m/s`
- `geofence_max_margin_m = 2.5 m`
- `geofence_runtime_margin_m = 0.5 m` (SBLP goal generation)

## Dynamic Update Rules (H1–H16)
- Flat `{"polygon": [...]}` payload schema strictly enforced; unsupported keys rejected (`H8`).
- Polygons with `< 3` vertices (`H6`) or self-intersections (`H7`) rejected with rollback and `GEOFENCE_UPDATE_REJECTED`.
- Concave polygons (`H14`), shrink invalidation (`H4`), footprint exclusion (`H5`), monotonic version ordering (`H13`), and peer isolation (`H10`) validated.
