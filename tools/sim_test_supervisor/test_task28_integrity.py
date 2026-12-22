"""Deterministic regression tests for Task 28 P5 evaluation, cancellation, manifest,
contact-health, and synthetic wheel-timestamp integrity.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_helpers import (  # noqa: E402
    build_dynamic_manifest,
    evaluate_contact_recorder_health,
    extract_all_goal_rows,
    safe_float,
    summarize_cancel_lifecycle,
)
from task28_audit_and_synth import run_single_synthetic  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def test_extract_all_goal_rows_preserves_intermediate_sequential_goals():
    summary = {
        "goals": [
            {"wp_id": "s_g01", "goal_idx": 0, "goal": [6.0, 6.0], "status": "SUCCEEDED", "phys_err_m": 1.34, "est_err_m": 1.98},
            {"wp_id": "s_g02", "goal_idx": 1, "goal": [0.0, 12.0], "status": "SUCCEEDED", "phys_err_m": 2.34, "est_err_m": 1.98},
            {"wp_id": "s_g03", "goal_idx": 2, "goal": [-6.0, 4.0], "status": "SUCCEEDED", "phys_err_m": 2.72, "est_err_m": 1.98},
        ]
    }
    rows = extract_all_goal_rows("s", summary)
    assert len(rows) == 3
    assert [r["wp_id"] for r in rows] == ["s_g01", "s_g02", "s_g03"]
    assert [r["phys_err_m"] for r in rows] == [1.34, 2.34, 2.72]
    assert rows[0]["settled_phys_err_m"] is None


def test_cancel_lifecycle_keeps_request_response_and_terminal_distinct():
    no_cancel = summarize_cancel_lifecycle(None, None, None, None, "SUCCEEDED", 42.0)
    assert not no_cancel["cancel_requested"]
    assert no_cancel["cancel_ack_t_s"] is None
    assert no_cancel["cancel_resp_return_code"] is None

    accepted = summarize_cancel_lifecycle(10.0, 10.12, 0, 1, "CANCELED", 10.45)
    assert accepted["cancel_requested"]
    assert accepted["cancel_req_t_s"] == 10.0
    assert accepted["cancel_resp_t_s"] == 10.12
    assert accepted["cancel_ack_t_s"] == 10.12
    assert accepted["terminal_t_s"] == 10.45
    assert accepted["cancel_resp_t_s"] != accepted["terminal_t_s"]

    rejected = summarize_cancel_lifecycle(10.0, 10.08, 1, 0, "SUCCEEDED", 10.30)
    assert rejected["cancel_requested"]
    assert rejected["cancel_ack_t_s"] is None
    assert rejected["cancel_resp_return_code"] == 1


def test_safe_float_never_substitutes_zero_for_missing_or_nonfinite():
    assert safe_float(None) is None
    assert safe_float("") is None
    assert safe_float(float("nan")) is None
    assert safe_float(float("inf")) is None
    assert safe_float(float("-inf")) is None
    assert safe_float(False) is None
    assert safe_float("0.0") == 0.0
    assert safe_float(0) == 0.0


def test_contact_recorder_health_distinguishes_observed_zero_from_fault():
    ok_zero = evaluate_contact_recorder_health(True, -2, 50.0, True, 0, 0, 0)
    assert ok_zero["recorder_healthy"]
    assert ok_zero["observation_status"] == "observed_zero_contact"

    fault = evaluate_contact_recorder_health(True, -2, 50.0, False, 0, 0, 0)
    assert not fault["recorder_healthy"]
    assert fault["observation_status"] == "unobserved_or_recorder_fault"

    hit = evaluate_contact_recorder_health(True, -2, 50.0, True, 2048, 2, 2)
    assert hit["recorder_healthy"]
    assert hit["observation_status"] == "contact_detected"


def test_dynamic_manifest_matches_real_git_head():
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    m = build_dynamic_manifest(
        REPO,
        "test_manifest",
        tracked_rel_paths=["src/2_ugv_fleet_brain/ugv_localization/config/terramechanic_odometry.yaml"],
    )
    assert m["git_head"] == head
    assert len(m["git_head"]) == 40
    assert m["file_sha256"]["src/2_ugv_fleet_brain/ugv_localization/config/terramechanic_odometry.yaml"] is not None


def test_synthetic_wheel_timestamp_delay_reproduction():
    r_clean = run_single_synthetic("t_clean", "deterministic", False, every_n=None, duration_s=10.0)
    r_rec4 = run_single_synthetic("t_rec4", "deterministic", False, every_n=4, duration_s=10.0)
    r_src4 = run_single_synthetic("t_src4", "deterministic", True, every_n=4, duration_s=10.0)
    assert math.isclose(r_clean["output_x_m"], 4.968, abs_tol=0.05)
    assert r_rec4["dup_timestamps"] > 0
    assert r_rec4["output_x_m"] < r_clean["output_x_m"] - 1.0
    assert math.isclose(r_src4["output_x_m"], r_clean["output_x_m"], abs_tol=0.05)
    assert r_src4["dup_timestamps"] == 0
