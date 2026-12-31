#!/usr/bin/env python3
"""Task 37 P2/P4/P8 deterministic tests:
  - Independent rasterizer detects ALL 5 intentional faults:
      axis_reversal, one_cell_shift, wrong_origin, missing_occupied, unknown_to_free
  - Independent partial-DEM classification matches the fixed C++ contract
  - Hardened stationary runner validity checks reject:
      spawn failure, XY mismatch > 0.25 m, despawn/respawn, missing telemetry,
      unconfirmed removal, and incompatible resume summary.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from task37_independent_raster import (  # noqa: E402
    classify_and_rasterize_reference,
    inject_fault,
    occupancy_confusion_matrix,
    validate_occupancy_with_metadata,
)
from task37_runner_guards import evaluate_run_validity, validate_resume_summary  # noqa: E402


def _make_ref_grid():
    dem = np.zeros((30, 30), dtype=np.float32)
    pts = []
    # Asymmetric ground + obstacle pattern so axis_reversal & one_cell_shift ALWAYS change cells!
    for i in range(10):
        x = 2.0 + (i % 5) * 1.5
        y = 2.0 + (i // 5) * 1.5
        pts.append([x, y, 0.0])
        pts.append([x + 0.05, y, 0.0])
    # Obstacle cluster in upper-right quadrant ONLY
    for k in range(4):
        pts.append([9.1 + (k % 2) * 0.05, 11.1 + (k // 2) * 0.05, 1.0])
    arr = np.asarray(pts, dtype=np.float32)
    return classify_and_rasterize_reference(
        arr, sensor_x=0.0, sensor_y=0.0, dem=dem, confidence=1.0,
        dem_origin_x=0.0, dem_origin_y=0.0, dem_flip_y=False,
        grid_size=24.0, grid_res=0.5, center_x=8.0, center_y=8.0,
    )


@pytest.mark.parametrize("fault", [
    "axis_reversal",
    "one_cell_shift",
    "wrong_origin",
    "missing_occupied",
    "unknown_to_free",
])
def test_01_independent_validator_catches_all_five_faults(fault):
    ref = _make_ref_grid()
    bad_occ, bad_orig = inject_fault(ref["occupancy"], (ref["origin_x"], ref["origin_y"]), fault)
    res = validate_occupancy_with_metadata(
        ref["occupancy"], bad_occ,
        (ref["origin_x"], ref["origin_y"]), bad_orig,
        ref["resolution"], ref["resolution"],
    )
    assert res["valid"] is False, f"Validator FAILED to catch fault={fault}!"
    if fault == "missing_occupied":
        assert res["confusion"]["occ_as_free"] > 0
    elif fault == "unknown_to_free":
        assert res["confusion"]["unk_as_free"] > 0
    elif fault == "wrong_origin":
        assert res["origin_err_m"] == pytest.approx(0.25, abs=1e-6)
    else:
        assert res["confusion"]["total_disagreements"] > 0


def test_02_independent_rasterizer_clean_matches_zero_disagreement():
    ref = _make_ref_grid()
    res = validate_occupancy_with_metadata(
        ref["occupancy"], ref["occupancy"].copy(),
        (ref["origin_x"], ref["origin_y"]), (ref["origin_x"], ref["origin_y"]),
        ref["resolution"], ref["resolution"],
    )
    assert res["valid"] is True
    assert res["confusion"]["total_disagreements"] == 0
    assert res["confusion"]["occ_as_occ"] >= 1
    assert res["confusion"]["free_as_free"] >= 1
    assert res["confusion"]["unk_as_unk"] >= 1


def test_03_independent_partial_dem_contract():
    dem = np.zeros((11, 11), dtype=np.float32)  # [0, 10]
    pts = []
    for i in range(8):
        x, y = 2.0 + (i % 4) * 1.5, 2.0 + (i // 4) * 1.5
        pts.extend([[x, y, 0.0], [x + 0.05, y, 0.0]])
    pts.extend([[20.10, 20.10, 0.0], [20.15, 20.10, 0.9]])
    arr = np.asarray(pts, dtype=np.float32)
    r_hi = classify_and_rasterize_reference(
        arr, 0.0, 0.0, dem, 1.0,
        dem_origin_x=0.0, dem_origin_y=0.0, dem_flip_y=False,
        tau_prior=0.4, tau_local=0.4, self_radius=0.5, max_range=100.0,
        min_height=-1e5, max_height=1e5, grid_size=4.0, grid_res=0.5,
        center_x=20.0, center_y=20.0,
    )
    gx = int(np.floor((20.15 - r_hi["origin_x"]) / 0.5))
    gy = int(np.floor((20.10 - r_hi["origin_y"]) / 0.5))
    assert r_hi["occupancy"][gy, gx] == -1  # NO evidence outside DEM at conf=1.0!
    assert r_hi["obstacle_points"] == 0

    r_lo = classify_and_rasterize_reference(
        arr, 0.0, 0.0, dem, 0.5,
        dem_origin_x=0.0, dem_origin_y=0.0, dem_flip_y=False,
        tau_prior=0.4, tau_local=0.4, self_radius=0.5, max_range=100.0,
        min_height=-1e5, max_height=1e5, grid_size=4.0, grid_res=0.5,
        center_x=20.0, center_y=20.0,
    )
    assert r_lo["occupancy"][gy, gx] == 100
    assert r_lo["obstacle_points"] == 1


def _good_run_record():
    return {
        "exp_id": "t37_fwd_N0",
        "code_commit": "abc123",
        "requested_xy": [0.0, 0.0],
        "spawn_returncode": 0,
        "spawn_success_logged": True,
        "settled_xy": [0.01, 0.01],
        "acquisition_xy": [0.01, 0.01],
        "final_xy": [0.01, 0.01],
        "xy_tol_m": 0.25,
        "unique_entity_ids": [101],
        "despawn_count": 0,
        "respawn_count": 0,
        "matched_group_count": 40,
        "dup_src_ns": 0,
        "rev_src_ns": 0,
        "removal_confirmed_true": True,
        "absent_after_removal": True,
    }


def test_04_runner_guards_accept_valid_and_reject_every_defect():
    ok, reasons = evaluate_run_validity(_good_run_record())
    assert ok is True and reasons == []

    cases = [
        ({"spawn_returncode": -9}, "spawn_failed"),
        ({"spawn_success_logged": False}, "spawn_unconfirmed"),
        ({"settled_xy": [78.0, 86.0]}, "settled_xy_mismatch"),
        ({"acquisition_xy": [42.0, -82.0]}, "acquisition_xy_mismatch"),
        ({"unique_entity_ids": [101, 102]}, "multiple_entity_ids"),
        ({"despawn_count": 1}, "unexpected_despawn"),
        ({"respawn_count": 1}, "unexpected_respawn"),
        ({"matched_group_count": 0}, "missing_matched_telemetry"),
        ({"removal_confirmed_true": False}, "removal_unconfirmed"),
        ({"absent_after_removal": False}, "entity_present_after_removal"),
    ]
    for patch, exp_code in cases:
        rec = _good_run_record()
        rec.update(patch)
        ok_b, rsn = evaluate_run_validity(rec)
        assert ok_b is False and any(exp_code in r for r in rsn), (patch, rsn)


def test_05_resume_summary_rejects_stale_or_invalid_provenance():
    good = _good_run_record()
    good["valid"] = True
    assert validate_resume_summary(good, expected_commit="abc123", expected_xy=(0.0, 0.0))[0] is True
    assert validate_resume_summary(good, expected_commit="def456", expected_xy=(0.0, 0.0))[0] is False
    assert validate_resume_summary(good, expected_commit="abc123", expected_xy=(74.0, -78.0))[0] is False
    bad = dict(good, valid=False)
    assert validate_resume_summary(bad, expected_commit="abc123", expected_xy=(0.0, 0.0))[0] is False
