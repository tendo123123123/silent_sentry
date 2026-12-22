#!/usr/bin/env python3
"""Task 31 live Gazebo geofence & repeated-termination fixture driver.

Exercises:
  - D5_invalid_update: publishes valid beta + invalid polygon micro-burst while stationary;
    confirms SBLP rejects it atomically and leaves runtime config unchanged.
  - D6_shrink_invalidates: lets SBLP dispatch a goal, then publishes valid shrink polygon
    excluding that goal; confirms SBLP cancels the invalidated active goal cleanly.
  - D7_no_valid_candidate: tiny polygon (2x2 m) where l_min=8 m cannot fit any waypoint;
    confirms safe hold (0 dispatches) and clean termination.
  - E5_repeat_term: sends /sblp/terminate_session twice sequentially and confirms idempotence
    and 0 post-termination dispatches.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String
from std_srvs.srv import Trigger


class FixtureNode(Node):
    def __init__(self, fixture: str):
        super().__init__(
            "task31_geofence_fixture",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.fixture = fixture
        self.mb_pub = self.create_publisher(String, "/sblp/micro_burst", 10)
        self.term_cli = self.create_client(Trigger, "/sblp/terminate_session")
        self.events: list[dict] = []
        self.states: list[dict] = []
        self.create_subscription(String, "/sblp/event", self._ev_cb, 20)
        self.create_subscription(String, "/sblp/session_state", self._st_cb, 20)

    def _ev_cb(self, msg: String):
        try:
            self.events.append(json.loads(msg.data))
        except Exception:
            pass

    def _st_cb(self, msg: String):
        try:
            self.states.append(json.loads(msg.data))
        except Exception:
            pass

    def _spin_for(self, wall_s: float):
        t0 = time.monotonic()
        while time.monotonic() - t0 < wall_s:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _call_term(self) -> tuple[bool, str]:
        if not self.term_cli.wait_for_service(timeout_sec=3.0):
            return False, "service_unavailable"
        fut = self.term_cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 4.0:
            rclpy.spin_once(self, timeout_sec=0.05)
        if fut.done() and fut.result() is not None:
            return bool(fut.result().success), str(fut.result().message)
        return False, "timeout"

    def run(self) -> dict:
        self._spin_for(2.5)
        res: dict = {"fixture": self.fixture}
        if self.fixture == "D5_invalid_update":
            # Send invalid micro-burst (valid beta + invalid bowtie polygon)
            self.mb_pub.publish(String(data=json.dumps({"beta": 2.9, "polygon": [[0, 0], [10, 10], [10, 0], [0, 10]]})))
            self._spin_for(4.0)
            ok, msg = self._call_term()
            self._spin_for(3.0)
            res.update({"terminate_ok": ok, "terminate_msg": msg})
        elif self.fixture == "D6_shrink_invalidates":
            # Wait for first goal dispatch
            t0 = time.monotonic()
            while not any(e.get("event") == "DISPATCHED" for e in self.events) and time.monotonic() - t0 < 12.0:
                rclpy.spin_once(self, timeout_sec=0.05)
            # Shrink polygon tightly around origin [-2,2]x[-2,2] so any l>=8m goal is outside!
            self.mb_pub.publish(String(data=json.dumps({"polygon": [[-2, -2], [2, -2], [2, 2], [-2, 2]]})))
            self._spin_for(5.0)
            ok, msg = self._call_term()
            self._spin_for(4.0)
            res.update({
                "invalidated_cancel_seen": any(
                    e.get("cancel_reason") == "geofence_invalidated_goal" for e in self.events
                ),
                "terminate_ok": ok, "terminate_msg": msg,
            })
        elif self.fixture == "D7_no_valid_candidate":
            # Started with tiny polygon [-1,1]x[-1,1]; observe safe hold (0 dispatches)
            self._spin_for(8.0)
            ok, msg = self._call_term()
            self._spin_for(2.5)
            res.update({"terminate_ok": ok, "terminate_msg": msg})
        elif self.fixture == "E5_repeat_term":
            t0 = time.monotonic()
            while not any(e.get("event") == "DISPATCHED" for e in self.events) and time.monotonic() - t0 < 12.0:
                rclpy.spin_once(self, timeout_sec=0.05)
            self._spin_for(2.0)
            ok1, msg1 = self._call_term()
            self._spin_for(1.0)
            ok2, msg2 = self._call_term()
            self._spin_for(4.0)
            res.update({"term1": [ok1, msg1], "term2": [ok2, msg2]})
        res["dispatched_count"] = sum(1 for e in self.events if e.get("event") == "DISPATCHED")
        res["canceled_count"] = sum(1 for e in self.events if e.get("event") == "CANCELED")
        res["final_state"] = self.states[-1].get("state") if self.states else "UNKNOWN"
        res["events"] = self.events
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True, choices=["D5_invalid_update", "D6_shrink_invalidates", "D7_no_valid_candidate", "E5_repeat_term"])
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = FixtureNode(args.fixture)
    try:
        res = node.run()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    (args.out_dir / "fixture_result.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
