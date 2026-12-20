"""End-to-end synthetic ROS 2 tests for silent_sentry_recorder (Task 04 Parts 4-6)."""

from __future__ import annotations

import json
import math
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

from silent_sentry_recorder import (
    RecordingExistsError,
    TopicSpec,
    create_recording_dir,
    export_topic_to_eval_json,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
RECORDER_SRC = str(REPO_ROOT / "tools" / "silent_sentry_recorder")
EVAL_SRC = str(REPO_ROOT / "tools" / "silent_sentry_eval")


def _ros_env(domain_id: int = 97) -> dict[str, str]:
    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = str(domain_id)
    env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    env["PYTHONPATH"] = f"{RECORDER_SRC}:{EVAL_SRC}:{env.get('PYTHONPATH', '')}"
    return env


def _run_pair(
    tmp_path: pathlib.Path,
    *,
    scenario: str,
    topics: list[str],
    use_sim_time: bool = False,
    duration_s: float = 3.5,
    idle_timeout_s: float = 0.6,
    count: int = 20,
    rate_hz: float = 20.0,
    domain_id: int = 97,
) -> tuple[pathlib.Path, list[dict], dict]:
    rec_cmd = [
        sys.executable, "-m", "silent_sentry_recorder", "record",
        "--output-dir", str(tmp_path),
        "--run-tag", scenario,
        "--duration-s", str(duration_s),
        "--idle-timeout-s", str(idle_timeout_s),
    ]
    if use_sim_time:
        rec_cmd.append("--use-sim-time")
    for t in topics:
        rec_cmd.extend(["--topic", t])

    pub_cmd = [
        sys.executable, "-m", "silent_sentry_recorder.synthetic_pubs",
        "--scenario", scenario,
        "--count", str(count),
        "--rate-hz", str(rate_hz),
    ]
    env = _ros_env(domain_id)
    rec = subprocess.Popen(rec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    time.sleep(0.25)
    pub = subprocess.Popen(pub_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    pub_rc = pub.wait(timeout=15)
    rec_out, rec_err = rec.communicate(timeout=15)
    assert pub_rc == 0, f"Publisher failed ({pub_rc})"
    assert rec.returncode == 0, f"Recorder failed ({rec.returncode}): {rec_err}"

    rec_dir = pathlib.Path(rec_out.strip().splitlines()[-1])
    manifest = json.loads((rec_dir / "manifest.json").read_text(encoding="utf-8"))
    def _reject_const(tok: str) -> None:
        raise ValueError(f"Non-standard JSON literal: {tok}")
    rows = [
        json.loads(line, parse_constant=_reject_const)
        for line in (rec_dir / "observations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rec_dir, rows, manifest


def test_01_uniform_publication(tmp_path: pathlib.Path):
    _, rows, manifest = _run_pair(
        tmp_path, scenario="uniform", topics=["/synth/ref:geometry_msgs/PoseStamped"], count=20, rate_hz=20.0
    )
    assert manifest["total_messages_received"] == 20
    assert manifest["shutdown_status"] == "clean"
    assert len(rows) == 20
    assert [r["recorder_seq"] for r in rows] == list(range(20))
    assert manifest["ros_distro"] == "jazzy"
    assert manifest["files"]["observations.jsonl"]["sha256"]


def test_02_multiple_frequencies_async(tmp_path: pathlib.Path):
    _, rows, manifest = _run_pair(
        tmp_path,
        scenario="multirate",
        topics=[
            "/synth/fast:geometry_msgs/PoseStamped",
            "/synth/mid:nav_msgs/Odometry",
            "/synth/slow:std_msgs/Float64",
        ],
    )
    st = manifest["per_topic_stats"]
    assert st["/synth/fast"]["count"] == 20
    assert st["/synth/mid"]["count"] == 10
    assert st["/synth/slow"]["count"] == 5
    assert len(rows) == 35  # individual async rows, never artificially merged


def test_03_artificial_delivery_delays(tmp_path: pathlib.Path):
    _, rows, _ = _run_pair(
        tmp_path, scenario="delayed", topics=["/synth/delayed:geometry_msgs/PoseStamped"], idle_timeout_s=0.8
    )
    assert len(rows) == 5
    mono_dts = [b["monotonic_receive_time_s"] - a["monotonic_receive_time_s"] for a, b in zip(rows, rows[1:])]
    src_dts = [b["source_time_s"] - a["source_time_s"] for a, b in zip(rows, rows[1:])]
    assert all(abs(d - 0.1) < 1e-6 for d in src_dts)
    assert max(mono_dts) > 0.18  # artificial delay clearly preserved


def test_04_paused_simulation_clock(tmp_path: pathlib.Path):
    _, rows, manifest = _run_pair(
        tmp_path,
        scenario="paused_clock",
        topics=["/clock:rosgraph_msgs/Clock", "/synth/paused:geometry_msgs/PoseStamped"],
        use_sim_time=True,
        idle_timeout_s=0.6,
    )
    assert manifest["clock_config"]["clock_domain"] == "sim"
    poses = [r for r in rows if r["topic"] == "/synth/paused"]
    assert len(poses) == 6
    assert all(r["ros_receive_time_s"] == pytest.approx(12.5, abs=1e-9) for r in poses)
    monos = [r["monotonic_receive_time_s"] for r in poses]
    assert all(b > a for a, b in zip(monos, monos[1:]))


def test_05_simulation_clock_reset(tmp_path: pathlib.Path):
    _, rows, _ = _run_pair(
        tmp_path,
        scenario="clock_reset",
        topics=["/clock:rosgraph_msgs/Clock", "/synth/reset:geometry_msgs/PoseStamped"],
        use_sim_time=True,
        idle_timeout_s=0.6,
    )
    poses = [r for r in rows if r["topic"] == "/synth/reset"]
    assert [r["source_time_s"] for r in poses] == [100.0, 100.5, 101.0, 0.0, 0.5, 1.0]


def test_06_unstamped_messages(tmp_path: pathlib.Path):
    _, rows, manifest = _run_pair(
        tmp_path,
        scenario="unstamped",
        topics=[
            "/synth/pose_unstamped:geometry_msgs/Pose",
            "/synth/float_unstamped:std_msgs/Float64",
        ],
    )
    assert len(rows) == 10
    for r in rows:
        assert r["source_time_s"] is None
        assert r["timestamp_provenance"] == "unstamped_message"
        assert "source_time_s" in r["missing_fields"]
    assert manifest["per_topic_stats"]["/synth/pose_unstamped"]["unstamped_count"] == 5
    assert manifest["per_topic_stats"]["/synth/float_unstamped"]["unstamped_count"] == 5


def test_07_duplicate_source_timestamps(tmp_path: pathlib.Path):
    _, rows, _ = _run_pair(
        tmp_path, scenario="duplicate_stamps", topics=["/synth/dup:geometry_msgs/PoseStamped"]
    )
    assert len(rows) == 3
    assert [r["source_time_s"] for r in rows] == [5.0, 5.0, 5.0]
    assert [r["values"]["pose"]["position"]["x"] for r in rows] == [1.0, 2.0, 3.0]


def test_08_out_of_order_source_timestamps(tmp_path: pathlib.Path):
    _, rows, _ = _run_pair(
        tmp_path, scenario="out_of_order", topics=["/synth/ooo:geometry_msgs/PoseStamped"]
    )
    assert [r["source_time_s"] for r in rows] == [1.0, 2.0, 4.0, 3.0, 5.0]
    assert [r["recorder_seq"] for r in rows] == [0, 1, 2, 3, 4]


def test_09_missing_nan_inf_observations(tmp_path: pathlib.Path):
    _, rows, manifest = _run_pair(
        tmp_path,
        scenario="missing_values",
        topics=[
            "/synth/missing:geometry_msgs/PoseStamped",
            "/synth/missing_f:std_msgs/Float64",
        ],
    )
    poses = [r for r in rows if r["topic"] == "/synth/missing"]
    floats = [r for r in rows if r["topic"] == "/synth/missing_f"]
    assert poses[0]["is_missing_data"] is False
    assert poses[1]["values"]["pose"]["position"]["x"] is None and poses[1]["is_missing_data"] is True
    assert poses[2]["values"]["pose"]["position"]["x"] is None and poses[2]["is_missing_data"] is True
    assert poses[3]["values"]["pose"]["position"]["x"] is None and poses[3]["is_missing_data"] is True
    assert floats[1]["values"]["data"] is None and floats[1]["is_missing_data"] is True
    assert manifest["per_topic_stats"]["/synth/missing"]["missing_data_count"] == 3


def _wait_for_recorded_messages(base_dir: pathlib.Path, prefix: str, min_lines: int = 3, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        matches = list(base_dir.glob(f"{prefix}_*/observations.jsonl"))
        if matches:
            text = matches[0].read_text(encoding="utf-8")
            if sum(1 for ln in text.splitlines() if ln.strip()) >= min_lines:
                return
        time.sleep(0.05)


def test_10_graceful_interruption(tmp_path: pathlib.Path):
    env = _ros_env(98)
    rec = subprocess.Popen(
        [
            sys.executable, "-m", "silent_sentry_recorder", "record",
            "--output-dir", str(tmp_path), "--run-tag", "sigint_test",
            "--topic", "/synth/live:geometry_msgs/PoseStamped",
            "--duration-s", "30",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    pub = subprocess.Popen(
        [sys.executable, "-m", "silent_sentry_recorder.synthetic_pubs", "--scenario", "infinite"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    _wait_for_recorded_messages(tmp_path, "sigint_test", min_lines=3)
    rec.send_signal(signal.SIGINT)
    out, err = rec.communicate(timeout=10)
    pub.terminate()
    pub.wait(timeout=5)
    assert rec.returncode == 0, err
    rec_dir = pathlib.Path(out.strip().splitlines()[-1])
    manifest = json.loads((rec_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["shutdown_status"] == "interrupted"
    assert manifest["interrupt_signal"] == "SIGINT"
    assert manifest["total_messages_received"] >= 3


def test_11_unexpected_publisher_termination(tmp_path: pathlib.Path):
    env = _ros_env(99)
    rec = subprocess.Popen(
        [
            sys.executable, "-m", "silent_sentry_recorder", "record",
            "--output-dir", str(tmp_path), "--run-tag", "pub_kill",
            "--topic", "/synth/live:geometry_msgs/PoseStamped",
            "--duration-s", "8.0", "--idle-timeout-s", "0.6",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    pub = subprocess.Popen(
        [sys.executable, "-m", "silent_sentry_recorder.synthetic_pubs", "--scenario", "infinite"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    _wait_for_recorded_messages(tmp_path, "pub_kill", min_lines=3)
    pub.kill()  # SIGKILL unexpected termination
    pub.wait(timeout=5)
    out, err = rec.communicate(timeout=10)
    assert rec.returncode == 0, err
    rec_dir = pathlib.Path(out.strip().splitlines()[-1])
    manifest = json.loads((rec_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["shutdown_status"] == "clean"
    assert manifest["total_messages_received"] >= 3


def test_12_existing_output_directory_collision(tmp_path: pathlib.Path):
    existing = tmp_path / "already_here"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("preserve me\n", encoding="utf-8")
    with pytest.raises(RecordingExistsError):
        create_recording_dir(tmp_path, exact_dir=existing)
    assert sentinel.read_text(encoding="utf-8") == "preserve me\n"


def test_13_export_and_frozen_evaluator_analytical_check(tmp_path: pathlib.Path):
    rec_dir, _, _ = _run_pair(
        tmp_path,
        scenario="eval_pair",
        topics=["/synth/gt:geometry_msgs/PoseStamped", "/synth/est:geometry_msgs/PoseStamped"],
        domain_id=100,
    )
    gt_json = export_topic_to_eval_json(
        recording_dir=rec_dir, topic="/synth/gt", output_path=tmp_path / "gt.json", child_frame_id="base_footprint"
    )
    est_json = export_topic_to_eval_json(
        recording_dir=rec_dir, topic="/synth/est", output_path=tmp_path / "est.json", child_frame_id="base_footprint"
    )
    # Run frozen silent_sentry_eval v0.1.0 via Python import (zero edits to eval pkg)
    sys.path.insert(0, EVAL_SRC)
    from silent_sentry_eval import align_and_evaluate
    from silent_sentry_eval.io import load_stream_json

    report = align_and_evaluate(load_stream_json(gt_json), load_stream_json(est_json))
    assert report.valid_sample_count == 5
    assert report.horizontal_rmse_m == pytest.approx(math.sqrt(6.0), abs=1e-12)
    assert report.mean_abs_error_m == pytest.approx(2.0, abs=1e-12)
    assert report.median_error_m == pytest.approx(2.0, abs=1e-12)
    assert report.p95_error_m == pytest.approx(3.8, abs=1e-12)
    assert report.max_error_m == pytest.approx(4.0, abs=1e-12)
    assert report.final_error_m == pytest.approx(4.0, abs=1e-12)
    assert report.provenance["reference"]["timestamp_provenances"] == ["header_stamp"]
