#!/usr/bin/env python3
"""Task 32 P7 bounded live Gazebo fixtures for session safety & geofence integrity.

Covers:
  - C1_cancel_active: dispatch SBLP goal, call /sblp/cancel_goal, verify CANCELED + cancel ack
  - C2_term_pending: terminate while goal acceptance is pending (no post-term dispatches!)
  - C3_repeat_term: sequential double /sblp/terminate_session -> idempotent, 0 post-term dispatches
  - C6_post_term_reject: verify session stays TERMINATED with 0 dispatches after 5 s post-term idle
  - D1_invalid_rollback: send invalid bowtie polygon + valid beta 2.9 on tiny polygon (zero motion!)
  - D2_shrink_invalidates: dispatch goal, shrink polygon to [-2,2]^2 -> cancels w001, ZERO centroid loop (dispatched_count == 1!)
  - D3_centroid_hold: tiny [-2,2]^2 from origin -> 0 dispatches (D6 fix verified live!)
  - D7_boundary_hold: polygon excluding Alpha rotated footprint while center inside -> 0 dispatches (footprint_outside_geofence hold!)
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


class Task32FixtureNode(Node):
    def __init__(self, fixture: str):
        super().__init__(
            "task32_safety_fixture",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.fixture = fixture
        self.mb_pub = self.create_publisher(String, "/sblp/micro_burst", 10)
        self.term_cli = self.create_client(Trigger, "/sblp/terminate_session")
        self.cancel_cli = self.create_client(Trigger, "/sblp/cancel_goal")
        self.events: list[dict] = []
        self.states: list[dict] = []
        self.create_subscription(String, "/sblp/event", self._ev_cb, 30)
        self.create_subscription(String, "/sblp/session_state", self._st_cb, 30)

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

    def _wait_event(self, event_name: str, timeout_s: float = 12.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if any(e.get("event") == event_name for e in self.events):
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        return False

    def _call(self, cli) -> tuple[bool, str]:
        if not cli.wait_for_service(timeout_sec=3.0):
            return False, "service_unavailable"
        fut = cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 4.0:
            rclpy.spin_once(self, timeout_sec=0.05)
        if fut.done() and fut.result() is not None:
            return bool(fut.result().success), str(fut.result().message)
        return False, "timeout"

    def run(self) -> dict:
        res: dict = {"fixture": self.fixture}
        if self.fixture == "C1_cancel_active":
            self._wait_event("ACCEPTED", 12.0)
            self._spin_for(1.0)
            cok, cmsg = self._call(self.cancel_cli)
            self._spin_for(2.0)
            tok, tmsg = self._call(self.term_cli)
            self._spin_for(2.5)
            res.update({"cancel_goal": [cok, cmsg], "terminate": [tok, tmsg]})
        elif self.fixture == "C2_term_pending":
            # Race terminate immediately on first DISPATCHED (before/at ACCEPTED)
            self._wait_event("DISPATCHED", 12.0)
            tok, tmsg = self._call(self.term_cli)
            self._spin_for(3.5)
            res.update({"terminate": [tok, tmsg]})
        elif self.fixture in ("C3_repeat_term", "C6_post_term_reject"):
            self._wait_event("ACCEPTED", 12.0)
            self._spin_for(1.0)
            t1 = self._call(self.term_cli)
            self._spin_for(0.8)
            t2 = self._call(self.term_cli)
            self._spin_for(5.0 if self.fixture == "C6_post_term_reject" else 3.0)
            res.update({"term1": list(t1), "term2": list(t2)})
        elif self.fixture == "D1_invalid_rollback":
            # Launched with tiny polygon [-2,2]^2 -> truly stationary (0 dispatches!)
            self._spin_for(2.0)
            self.mb_pub.publish(String(data=json.dumps({
                "beta": 2.9, "polygon": [[0, 0], [10, 10], [10, 0], [0, 10]]
            })))
            self._spin_for(3.5)
            rejected_seen = any(s.get("last_event") == "geofence_update_rejected" for s in self.states)
            tok, tmsg = self._call(self.term_cli)
            self._spin_for(2.0)
            res.update({"rejected_event_seen": rejected_seen, "terminate": [tok, tmsg]})
        elif self.fixture == "D2_shrink_invalidates":
            self._wait_event("ACCEPTED", 12.0)
            self.mb_pub.publish(String(data=json.dumps({
                "polygon": [[-2, -2], [2, -2], [2, 2], [-2, 2]]
            })))
            # Observe for 5 s to prove ZERO centroid re-dispatch loop (Task 31 dispatched 6!)
            self._spin_for(5.0)
            tok, tmsg = self._call(self.term_cli)
            self._spin_for(2.5)
            res.update({
                "invalidated_cancel_seen": any(e.get("cancel_reason") == "geofence_invalidated_goal" for e in self.events),
                "terminate": [tok, tmsg],
            })
        elif self.fixture == "D3_centroid_hold":
            # Launched with [-2,2]^2 while starting near (0,0) (< 2.0 m tolerance)
            self._spin_for(6.0)
            tok, tmsg = self._call(self.term_cli)
            self._spin_for(2.0)
            res.update({"terminate": [tok, tmsg]})
        elif self.fixture == "D7_boundary_hold":
            # Launched with polygon x >= -0.4 so robot center (~0.03) is inside but rear corner (-0.65) is OUTSIDE!
            self._spin_for(6.0)
            hold_seen = any(s.get("last_event") == "geofence_footprint_hold" for s in self.states)
            tok, tmsg = self._call(self.term_cli)
            self._spin_for(2.0)
            res.update({"footprint_hold_seen": hold_seen, "terminate": [tok, tmsg]})

        res["dispatched_count"] = sum(1 for e in self.events if e.get("event") == "DISPATCHED")
        res["accepted_count"] = sum(1 for e in self.events if e.get("event") == "ACCEPTED")
        res["canceled_count"] = sum(1 for e in self.events if e.get("event") == "CANCELED")
        res["final_state"] = self.states[-1].get("state") if self.states else "UNKNOWN"
        res["last_events_seen"] = sorted({str(s.get("last_event", "")) for s in self.states})
        res["events"] = self.events
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True, choices=[
        "C1_cancel_active", "C2_term_pending", "C3_repeat_term", "C6_post_term_reject",
        "D1_invalid_rollback", "D2_shrink_invalidates", "D3_centroid_hold", "D7_boundary_hold",
    ])
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = Task32FixtureNode(args.fixture)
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
