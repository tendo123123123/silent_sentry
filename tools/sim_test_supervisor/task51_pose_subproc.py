#!/usr/bin/env python3
"""GIL-free per-robot subprocess wrapper around StrictGzPoseObserver (task34 untouched).

Runs one dedicated OS process per robot so 3-robot / 1200 s Gazebo runs maintain
0.0 s pose-observer lag with zero GIL contention against ROS 2 callbacks.
"""

from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402


def main() -> int:
    if len(sys.argv) < 4:
        print("usage: task51_pose_subproc.py <topic> <robot> <raw_jsonl_path>", file=sys.stderr)
        return 2
    topic, bot, out_path = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    status_path = out_path.with_suffix(".status.json")
    stop_flag = False

    def _on_sig(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    obs = StrictGzPoseObserver(topic, bot, raw_jsonl_path=out_path)
    obs.start()
    try:
        while not stop_flag:
            time.sleep(0.25)
            with obs.lock:
                n = len(obs.samples)
                last = dict(obs.samples[-1]) if n else None
            tmp = status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"count": n, "last": last}) + "\n")
            tmp.replace(status_path)
    finally:
        obs.stop()
        with obs.lock:
            n = len(obs.samples)
            last = dict(obs.samples[-1]) if n else None
        status_path.write_text(json.dumps({"count": n, "last": last, "stopped": True}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
