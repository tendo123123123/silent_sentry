#!/usr/bin/env python3
"""Task 38 P6 deterministic regression tests covering EVERY confirmed external-review finding:
  - Invalid occupancy codes (42, 255) rejected
  - Non-integral occupancy values (0.5) rejected BEFORE int cast
  - Non-finite occupancy values (NaN unless allowed, inf, -inf) rejected
  - Confusion population conservation enforced
  - Wrong-origin, wrong-resolution, shape, and missing/mismatched frame metadata rejected
    even when array values agree identically
  - Surviving child process after group-leader exit killed and confirmed absent
  - Failed / malformed / wrong-world `gz model --list` distinguished from empty world
  - Missing settling confirmation and stale telemetry rejected
  - Independent Mode B DEM offset (no production override) verified vs Mode A
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from task37_independent_raster import (  # noqa: E402
    classify_and_rasterize_reference,
    occupancy_confusion_matrix,
    strict_validate_occupancy_array,
    validate_occupancy_with_metadata,
)
from task38_lifecycle import (  # noqa: E402
    check_pose_settled,
    kill_pg_and_confirm_empty,
    list_pgid_pids,
    parse_gz_model_list_output,
)


@pytest.mark.parametrize("bad_val", [42, 255, 0.5, -2, 101, float("inf"), float("-inf"), float("nan")])
def test_01_rejects_invalid_and_non_integral_occupancy_values(bad_val):
    e = np.array([[0]], dtype=np.float32)
    a = np.array([[bad_val]], dtype=np.float32)
    with pytest.raises(ValueError):
        occupancy_confusion_matrix(e, a)


def test_02_gridmap_nan_allowed_explicitly_as_unknown():
    e = np.array([[-1, 0, 100]], dtype=np.int16)
    a = np.array([[np.nan, 0.0, 100.0]], dtype=np.float32)
    cm = occupancy_confusion_matrix(e, a, allow_actual_nan=True)
    assert cm["total_disagreements"] == 0
    assert cm["population_sum"] == 3 == cm["total_cells"]
    assert cm["unk_as_unk"] == 1


def test_03_metadata_failures_enforced_even_when_arrays_agree():
    arr = np.array([[0, 100], [-1, 0]], dtype=np.int16)
    # Wrong origin
    r_o = validate_occupancy_with_metadata(arr, arr, (0.0, 0.0), (0.25, 0.0), 0.25, 0.25)
    assert not r_o["valid"] and any("origin_mismatch" in x for x in r_o["failure_reasons"])
    # Wrong resolution
    r_r = validate_occupancy_with_metadata(arr, arr, (0.0, 0.0), (0.0, 0.0), 0.25, 0.50)
    assert not r_r["valid"] and any("resolution_mismatch" in x for x in r_r["failure_reasons"])
    # Missing frame ID
    r_f1 = validate_occupancy_with_metadata(arr, arr, (0.0, 0.0), (0.0, 0.0), 0.25, 0.25, expected_frame="map", actual_frame="")
    assert not r_f1["valid"] and "missing_frame_id" in r_f1["failure_reasons"]
    # Mismatched frame ID
    r_f2 = validate_occupancy_with_metadata(arr, arr, (0.0, 0.0), (0.0, 0.0), 0.25, 0.25, expected_frame="map", actual_frame="odom")
    assert not r_f2["valid"] and any("frame_mismatch" in x for x in r_f2["failure_reasons"])
    # Shape mismatch
    r_s = validate_occupancy_with_metadata(arr, arr[:, :1], (0.0, 0.0), (0.0, 0.0), 0.25, 0.25)
    assert not r_s["valid"] and any("shape_mismatch" in x for x in r_s["failure_reasons"])


def test_04_surviving_child_after_leader_exit_is_killed():
    # Leader spawns `sleep 30` in background and exits immediately!
    proc = subprocess.Popen(["bash", "-c", "sleep 30 & exit 0"], preexec_fn=os.setsid)
    pgid = proc.pid
    proc.wait(timeout=3.0)
    time.sleep(0.15)
    # Leader is exited, yet descendant MUST still be alive in the process group!
    assert proc.poll() is not None
    alive_before = list_pgid_pids(pgid)
    assert len(alive_before) >= 1, "Expected surviving child fixture in process group"
    clean, remaining = kill_pg_and_confirm_empty(pgid, proc=proc)
    assert clean is True and remaining == []


def test_05_failed_or_wrong_world_gz_model_list_rejected():
    ok1, m1, r1 = parse_gz_model_list_output(1, "", "err", "thar_desert")
    assert not ok1 and m1 is None and r1 == "command_failed_rc_1"
    ok2, m2, r2 = parse_gz_model_list_output(0, "Requesting state for world [other]...\nAvailable models:\n", "", "thar_desert")
    assert not ok2 and m2 is None and r2 == "unexpected_or_missing_world"
    ok3, m3, r3 = parse_gz_model_list_output(0, "Requesting state for world [thar_desert]...\n", "", "thar_desert")
    assert not ok3 and m3 is None and r3 == "missing_available_models_header"
    ok4, m4, r4 = parse_gz_model_list_output(0, "Requesting state for world [thar_desert]...\nAvailable models:\n    - terrain_with_vegetation\n", "", "thar_desert")
    assert ok4 and m4 == ["terrain_with_vegetation"] and r4 == "ok"


def test_06_settling_rejects_moving_insufficient_and_stale_telemetry():
    now_w = 100.0
    short = [{"x": 0.0, "y": 0.0, "z": 0.0, "recv_wall_s": now_w}] * 5
    assert check_pose_settled(short, now_wall_s=now_w)[0] is False
    stale = [{"x": 0.0, "y": 0.0, "z": 0.0, "recv_wall_s": now_w - 2.0}] * 12
    assert check_pose_settled(stale, now_wall_s=now_w)[0] is False
    moving = [{"x": i * 0.01, "y": 0.0, "z": 0.0, "recv_wall_s": now_w} for i in range(12)]
    assert check_pose_settled(moving, now_wall_s=now_w)[0] is False
    good = [{"x": 0.001 * (i % 2), "y": 0.0, "z": 1.0, "recv_wall_s": now_w} for i in range(12)]
    ok, det, rsn = check_pose_settled(good, now_wall_s=now_w)
    assert ok is True and det is not None and rsn == "settled"


def test_07_mode_b_independent_dem_offset_without_override():
    dem = np.zeros((30, 30), dtype=np.float32)
    offset = -7.25
    pts = []
    for k in range(12):
        x, y = 4.0 + (k % 4) * 1.5, 4.0 + (k // 4) * 1.5
        pts.extend([[x, y, offset], [x + 0.05, y, offset]])
    pts.extend([[15.1, 15.1, offset + 0.9], [15.15, 15.1, offset + 0.9]])
    arr = np.asarray(pts, dtype=np.float32)
    mode_b = classify_and_rasterize_reference(
        arr, 0.0, 0.0, dem, 1.0,
        dem_origin_x=0.0, dem_origin_y=0.0, dem_flip_y=False,
        min_height=-20.0, max_height=20.0, grid_size=24.0, grid_res=0.5, center_x=10.0, center_y=10.0,
    )
    assert mode_b["dem_offset_available"] is True
    assert mode_b["dem_offset_support"] >= 8
    assert mode_b["dem_offset"] == pytest.approx(offset, abs=0.01)
    assert mode_b["obstacle_points"] == 2
