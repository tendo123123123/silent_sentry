#!/usr/bin/env python3
"""Task 33 P2: Evaluation-only source-stamped Gazebo chassis pose observer.

Reads `/world/thar_desert/dynamic_pose/info` (gz.msgs.Pose_V) directly to obtain
GENUINE Gazebo simulation source timestamps (sec + nsec), avoiding the unstamped
geometry_msgs/msg/Pose limitation of `/ground_truth/pose`.

Never feeds pose into production localization, planning, or control.
"""

from __future__ import annotations

import re
import signal
import subprocess
import threading
import time
from typing import Any


_STAMP_SEC_RE = re.compile(r"sec:\s*(\d+)")
_STAMP_NSEC_RE = re.compile(r"nsec:\s*(\d+)")
_NAME_RE = re.compile(r'name:\s*"([^"]+)"')
_FLOAT_RE = re.compile(r"([xyz]):\s*([-+eE0-9.]+)")


def parse_pose_v_block(block: str, target_name: str = "alpha") -> dict[str, Any] | None:
    """Parse a single Pose_V protobuf text block from `gz topic -e`."""
    # Extract header timestamp
    hdr_idx = block.find("header {")
    if hdr_idx < 0:
        return None
    hdr_end = block.find("\npose {", hdr_idx)
    hdr_txt = block[hdr_idx:hdr_end] if hdr_end > hdr_idx else block[hdr_idx:hdr_idx + 200]
    ms = _STAMP_SEC_RE.search(hdr_txt)
    mn = _STAMP_NSEC_RE.search(hdr_txt)
    if not ms:
        return None
    sec = int(ms.group(1))
    nsec = int(mn.group(1)) if mn else 0
    src_t_s = sec + nsec * 1e-9

    # Locate exact pose block for target entity
    for part in block.split("\npose {")[1:]:
        nm = _NAME_RE.search(part[:160])
        if not nm or nm.group(1) != target_name:
            continue
        pos = {"x": 0.0, "y": 0.0, "z": 0.0}
        ori = {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}
        pi = part.find("position {")
        if pi >= 0:
            pe = part.find("}", pi)
            for k, v in _FLOAT_RE.findall(part[pi:pe]):
                pos[k] = float(v)
        oi = part.find("orientation {")
        if oi >= 0:
            oe = part.find("}", oi)
            for k, v in re.findall(r"([xyzw]):\s*([-+eE0-9.]+)", part[oi:oe]):
                ori[k] = float(v)
        return {
            "name": target_name,
            "src_sim_s": src_t_s,
            "x": pos["x"], "y": pos["y"], "z": pos["z"],
            "qx": ori["x"], "qy": ori["y"], "qz": ori["z"], "qw": ori["w"],
        }
    return None


class GzDynamicPoseObserver:
    """Background read-only observer capturing source-stamped Gazebo poses."""

    def __init__(self, topic: str = "/world/thar_desert/dynamic_pose/info", entity_name: str = "alpha"):
        self.topic = topic
        self.entity_name = entity_name
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = False
        self.lock = threading.Lock()
        self.samples: list[dict[str, Any]] = []
        self.dup_src_ts = 0
        self.rev_src_ts = 0
        self._last_src_t: float | None = None

    def start(self):
        self._stop = False
        self._proc = subprocess.Popen(
            ["stdbuf", "-oL", "gz", "topic", "-e", "-t", self.topic],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        assert self._proc is not None and self._proc.stdout is not None
        buf: list[str] = []
        for line in self._proc.stdout:
            if self._stop:
                break
            if line.startswith("header {") and buf:
                self._handle("".join(buf))
                buf = [line]
            else:
                buf.append(line)
        if buf and not self._stop:
            self._handle("".join(buf))

    def _handle(self, block: str):
        parsed = parse_pose_v_block(block, self.entity_name)
        if parsed is None:
            return
        recv_wall = time.monotonic()
        with self.lock:
            st = parsed["src_sim_s"]
            if self._last_src_t is not None:
                if st == self._last_src_t:
                    self.dup_src_ts += 1
                elif st < self._last_src_t:
                    self.rev_src_ts += 1
            self._last_src_t = st
            parsed["recv_wall_s"] = recv_wall
            parsed["seq"] = len(self.samples) + 1
            self.samples.append(parsed)

    def stop(self):
        self._stop = True
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.send_signal(signal.SIGINT)
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.terminate()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def summary(self) -> dict[str, Any]:
        with self.lock:
            n = len(self.samples)
            if n < 2:
                return {"topic": self.topic, "entity": self.entity_name, "samples": n, "rate_hz": None, "dup_src_ts": self.dup_src_ts, "rev_src_ts": self.rev_src_ts}
            dt_src = self.samples[-1]["src_sim_s"] - self.samples[0]["src_sim_s"]
            dt_wall = self.samples[-1]["recv_wall_s"] - self.samples[0]["recv_wall_s"]
            return {
                "topic": self.topic,
                "entity": self.entity_name,
                "samples": n,
                "src_span_s": round(dt_src, 4),
                "wall_span_s": round(dt_wall, 4),
                "rate_hz": round((n - 1) / dt_src, 2) if dt_src > 0 else None,
                "dup_src_ts": self.dup_src_ts,
                "rev_src_ts": self.rev_src_ts,
                "first_src_s": round(self.samples[0]["src_sim_s"], 4),
                "last_src_s": round(self.samples[-1]["src_sim_s"], 4),
            }
