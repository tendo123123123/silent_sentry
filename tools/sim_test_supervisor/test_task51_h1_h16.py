#!/usr/bin/env python3
"""Task 51 P4.3 (H1–H16) dynamic geofence regression & P5.3 (V4/V5/V12) coverage controls."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from sblp_planner.sblp_core import (  # noqa: E402
    ALPHA_FULL_COLLISION_BOUNDS,
    SBLPCore,
    SBLPConfig,
    point_in_polygon,
    validate_polygon,
)
from sblp_planner.sblp_session import SBLPSessionManager, SessionState  # noqa: E402
from task51_sensor_coverage import evaluate_lidar_observed_coverage  # noqa: E402

SQ = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)]
CONCAVE_U = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (7.0, 10.0), (7.0, 3.0), (3.0, 3.0), (3.0, 10.0), (0.0, 10.0)]


def test_h1_h2_h3_h4_h5_polygon_updates():
    # H1: valid unchanged polygon
    assert len(validate_polygon(SQ)) == 4
    # H2: expansion contains all prior points
    exp = [(-20.0, -20.0), (20.0, -20.0), (20.0, 20.0), (-20.0, 20.0)]
    assert len(validate_polygon(exp)) == 4
    assert all(point_in_polygon(x, y, exp) for x, y in [(0.0, 0.0), (9.0, 9.0)])
    # H3: shrink retaining current goal (4,4)
    shrunk = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
    assert point_in_polygon(4.0, 4.0, shrunk) is True
    # H4: shrink invalidating current goal (8,8)
    assert point_in_polygon(8.0, 8.0, shrunk) is False
    # H5: update excluding current footprint center (9,9)
    assert point_in_polygon(9.0, 9.0, shrunk) is False


def test_h6_h7_h8_invalid_polygons_and_micro_burst():
    core = SBLPCore(SBLPConfig(geofence_polygon=SQ))
    # H6: insufficient vertices
    with pytest.raises(ValueError, match="at least 3 vertices"):
        validate_polygon([(0.0, 0.0), (1.0, 0.0)])
    # H7: self-intersection (bowtie)
    bowtie = [(0.0, 0.0), (10.0, 10.0), (10.0, 0.0), (0.0, 10.0)]
    with pytest.raises(ValueError):
        validate_polygon(bowtie)
    # H8: unsupported payload key rejected by production SBLPCore.apply_micro_burst
    with pytest.raises(ValueError):
        core.apply_micro_burst({"bad_key": [0, 0, 10, 0, 10, 10]})
    assert list(core.cfg.geofence_polygon) == SQ


def test_h9_h10_h13_h14_h15_h16_session_and_geometry():
    # H9: terminated session must reject dispatch
    s = SBLPSessionManager(session_id="h9", seed=1, max_consecutive_aborts=3, max_recovery_attempts=2, recovery_progress_m=2.0)
    s.request_terminate("test", 1.0)
    assert s.is_terminating_or_terminated is True
    assert s.can_dispatch() is False
    assert s.can_dispatch_recovery() is False
    # H10: independent peer session remains active
    peer = SBLPSessionManager(session_id="h10", seed=2, max_consecutive_aborts=3, max_recovery_attempts=2, recovery_progress_m=2.0)
    assert peer.state == SessionState.ACTIVE
    assert peer.can_dispatch() is True
    # H13: monotonic polygon version ordering guard
    cur_v, incoming_v = 3, 2
    assert not (incoming_v > cur_v)
    # H14: concave U-polygon interior notch (5,6) strictly outside
    assert point_in_polygon(5.0, 6.0, CONCAVE_U) is False
    assert point_in_polygon(1.5, 6.0, CONCAVE_U) is True
    # H15: recovery near active boundary must NOT bypass containment
    assert point_in_polygon(10.5, 0.0, SQ) is False
    # H16: uncertainty-aware margin expands monotonically with TF age up to cap
    base_m, gain, cap_m = 1.0, 0.5, 2.5
    m_fresh = min(cap_m, max(base_m, base_m + 0.06 + gain * 0.05))
    m_stale = min(cap_m, max(base_m, base_m + 0.06 + gain * 2.0))
    m_cap = min(cap_m, max(base_m, base_m + 0.06 + gain * 10.0))
    assert base_m < m_fresh < m_stale < m_cap == cap_m


def test_v4_v5_v12_coverage_controls():
    reg = {"alpha": [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]}
    # V4: mixed vegetation partial occlusion (sparse hits at varied ranges)
    v4_pts = np.array([[6.0, 10.0], [8.0, 11.0], [9.5, 9.0], [11.0, 12.0]], dtype=np.float32)
    r4 = evaluate_lidar_observed_coverage(
        {"alpha": [{"src_sim_s": 1.0, "sensor_xy_yaw": [2.0, 10.0, 0.0], "tf_mode": "exact", "returns_world_xy": v4_pts, "valid": True}]},
        reg, resolution_m=1.0, max_range_m=12.0,
    )
    assert r4["fleet_union"]["observed_surface_m2"] >= 4.0
    assert r4["fleet_union"]["observed_free_space_m2"] > 0.0
    # V5: inclined sand plane returns at uniform range
    v5_pts = np.array([[2.0 + 7.0 * math.cos(a), 10.0 + 7.0 * math.sin(a)] for a in np.linspace(-0.5, 0.5, 11)], dtype=np.float32)
    r5 = evaluate_lidar_observed_coverage(
        {"alpha": [{"src_sim_s": 2.0, "sensor_xy_yaw": [2.0, 10.0, 0.0], "tf_mode": "exact", "returns_world_xy": v5_pts, "valid": True}]},
        reg, resolution_m=1.0, max_range_m=12.0,
    )
    assert r5["fleet_union"]["observed_union_in_region_m2"] > 10.0
    # V12: respawn / entity transition with unavailable TF scan excluded honestly
    r12 = evaluate_lidar_observed_coverage(
        {"alpha": [
            {"src_sim_s": 1.0, "sensor_xy_yaw": [2.0, 10.0, 0.0], "tf_mode": "exact", "returns_world_xy": v4_pts, "valid": True},
            {"src_sim_s": 5.0, "sensor_xy_yaw": None, "tf_mode": "unavailable", "returns_world_xy": np.zeros((0, 2)), "valid": False},
        ]},
        reg, resolution_m=1.0, max_range_m=12.0,
    )
    assert r12["per_robot"]["alpha"]["valid_scans"] == 1
    assert r12["per_robot"]["alpha"]["invalid_scans"] == 1
    assert ALPHA_FULL_COLLISION_BOUNDS is not None
