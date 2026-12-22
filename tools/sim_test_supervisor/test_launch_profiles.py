"""Unit/launch regression tests for versioned localization_profile resolution."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAUNCH = REPO / "src" / "2_ugv_fleet_brain" / "ugv_localization" / "launch" / "terramechanic_localization.launch.py"


def _resolve_params(profile: str) -> dict[str, dict[str, object]]:
    code = f"""
import sys
from launch import LaunchContext
from launch.actions import OpaqueFunction, SetLaunchConfiguration
import importlib.util

spec = importlib.util.spec_from_file_location("tl", "{LAUNCH}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
ld = mod.generate_launch_description()
ctx = LaunchContext()
ctx.launch_configurations["localization_profile"] = "{profile}"
for e in ld.entities:
    if isinstance(e, OpaqueFunction):
        acts = e.execute(ctx)
        for a in acts or []:
            if isinstance(a, SetLaunchConfiguration):
                a.execute(ctx)
print(dict(ctx.launch_configurations))
"""
    out = subprocess.check_output(["python3", "-c", code], text=True).strip()
    return eval(out)


def test_profile_legacy_t21():
    cfg = _resolve_params("legacy_t21")
    assert cfg["use_local_elevation_tracking"] == "false"
    assert cfg["height_gate_after_gravity"] == "false"
    assert cfg["ground_height_min"] == "-0.5"
    assert cfg["ground_height_max"] == "1.5"
    assert cfg["rolling_submap_distance"] == "50.0"
    assert cfg["use_trn_z_prior"] == "true"
    assert cfg["use_trn_yaw_prior"] == "true"


def test_profile_task22():
    cfg = _resolve_params("task22")
    assert cfg["use_local_elevation_tracking"] == "true"
    assert cfg["height_gate_after_gravity"] == "true"
    assert cfg["ground_height_min"] == "-3.0"
    assert cfg["ground_height_max"] == "3.0"
    assert cfg["rolling_submap_distance"] == "10.0"
    assert cfg["use_trn_z_prior"] == "true"
    assert cfg["use_trn_yaw_prior"] == "true"


def test_profile_task23():
    cfg = _resolve_params("task23")
    assert cfg["use_local_elevation_tracking"] == "true"
    assert cfg["height_gate_after_gravity"] == "true"
    assert cfg["ground_height_min"] == "-3.0"
    assert cfg["ground_height_max"] == "3.0"
    assert cfg["rolling_submap_distance"] == "10.0"
    assert cfg["use_trn_z_prior"] == "false"
    assert cfg["use_trn_yaw_prior"] == "true"
    assert cfg["align_trn_rp_to_ahrs"] == "false"


def test_profile_task24():
    cfg = _resolve_params("task24")
    assert cfg["use_local_elevation_tracking"] == "true"
    assert cfg["height_gate_after_gravity"] == "true"
    assert cfg["ground_height_min"] == "-3.0"
    assert cfg["ground_height_max"] == "3.0"
    assert cfg["rolling_submap_distance"] == "10.0"
    assert cfg["use_trn_z_prior"] == "false"
    assert cfg["use_trn_yaw_prior"] == "true"
    assert cfg["align_trn_rp_to_ahrs"] == "true"
