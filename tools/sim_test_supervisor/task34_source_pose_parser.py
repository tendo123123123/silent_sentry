#!/usr/bin/env python3
"""Task 34 P1: Strict, unambiguous Gazebo Pose_V text-protobuf parser & observer.

Closes ALL Task 33 parser defects:
  - Separates `sec:` and `nsec:` with strict line-anchored regexes (NEVER matches `sec:` inside `nsec:`).
  - Validates integer nanoseconds 0 <= nsec < 1_000_000_000 and exact int64 nanosecond timestamps.
  - Handles protobuf3 omitted zero fields correctly inside PRESENT sub-blocks ONLY:
      * Present `position {}` -> (0.0, 0.0, 0.0); MISSING `position` block -> REJECTED!
      * Present `orientation { w: 1 }` -> (0, 0, 0, 1); MISSING `orientation` block -> REJECTED!
      * Present `orientation {}` -> (0, 0, 0, 0) -> REJECTED by unit-quaternion norm check!
      * Omitted zero component in e.g. `orientation { z: 0.7071068 w: 0.7071068 }` -> VALID!
  - Never silently substitutes origin or identity quaternion for missing/truncated data.
  - Checks exact entity identity, balanced braces (rejects truncated/partial messages),
    finite values, duplicate/reversed timestamps, and despawn/respawn events.
"""

from __future__ import annotations

import json
import math
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

# Strict line-anchored field matchers (prevents `sec:` matching inside `nsec:`!)
_KV_LINE_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]*):\s*(.+?)\s*$")
_STRICT_INT_RE = re.compile(r"^-?\d+$")
_STRICT_UINT_RE = re.compile(r"^\d+$")
_NAME_LINE_RE = re.compile(r'^\s*name:\s*"([^"]*)"\s*$', re.MULTILINE)
_NS_PER_SEC = 1_000_000_000
_INT64_MAX = (1 << 63) - 1
_INT64_MIN = -(1 << 63)


def _extract_balanced_block(text: str, start_brace_idx: int) -> tuple[str | None, int]:
    """Return inner text of `{ ... }` starting at start_brace_idx, or (None, -1) if unbalanced."""
    if start_brace_idx < 0 or start_brace_idx >= len(text) or text[start_brace_idx] != "{":
        return None, -1
    depth = 0
    for i in range(start_brace_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_brace_idx + 1 : i], i
    return None, -1


def _extract_subblock(body: str, key: str) -> tuple[bool, str | None]:
    """Find top-level `key { ... }` inside `body`. Returns (found, inner_text_or_None_if_truncated)."""
    m = re.search(rf"^\s*{re.escape(key)}\s*\{{", body, re.MULTILINE)
    if not m:
        return False, None
    inner, end_idx = _extract_balanced_block(body, m.end() - 1)
    if inner is None:
        return True, None  # truncated / unbalanced!
    return True, inner


def _parse_stamp_block(inner: str) -> tuple[int | None, str | None]:
    """Strictly parse `stamp { ... }` into exact signed int64 nanoseconds."""
    seen: dict[str, int] = {}
    for raw_line in inner.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _KV_LINE_RE.match(line)
        if not m:
            return None, "malformed_timestamp_line"
        key, raw_val = m.group(1), m.group(2)
        if key not in ("sec", "nsec"):
            return None, f"unexpected_timestamp_field_{key}"
        if key in seen:
            return None, f"duplicate_timestamp_field_{key}"
        if any(ch.isspace() for ch in raw_val):
            return None, f"multiple_inline_timestamp_fields_{key}"
        if not _STRICT_INT_RE.match(raw_val):
            return None, f"malformed_timestamp_{key}"
        seen[key] = int(raw_val)

    sec = seen.get("sec", 0)
    nsec = seen.get("nsec", 0)
    if sec < 0:
        return None, "negative_seconds"
    if nsec < 0 or nsec >= _NS_PER_SEC:
        return None, "invalid_nanoseconds"
    stamp_ns = sec * _NS_PER_SEC + nsec
    if stamp_ns > _INT64_MAX or stamp_ns < _INT64_MIN:
        return None, "timestamp_int64_overflow"
    return stamp_ns, None


def _parse_vector_block(inner: str, allowed_keys: tuple[str, ...]) -> tuple[dict[str, float] | None, str | None]:
    vals = {k: 0.0 for k in allowed_keys}  # protobuf3 scalar default is 0.0 INSIDE a present block
    seen: set[str] = set()
    for raw_line in inner.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _KV_LINE_RE.match(line)
        if not m:
            return None, "malformed_line"
        k, raw = m.group(1), m.group(2)
        if any(ch.isspace() for ch in raw):
            return None, f"multiple_inline_fields_{k}"
        if k not in allowed_keys:
            return None, f"unexpected_field_{k}"
        if k in seen:
            return None, f"duplicate_field_{k}"
        try:
            fv = float(raw)
        except ValueError:
            return None, f"non_numeric_{k}"
        if not math.isfinite(fv):
            return None, f"non_finite_{k}"
        seen.add(k)
        vals[k] = fv
    return vals, None


def _parse_entity_id(p_inner: str) -> tuple[int | None, str | None]:
    """Extract and strictly validate entity `id:` from a pose block (ignoring nested blocks)."""
    # Strip nested `{ ... }` subblocks so we only inspect top-level pose fields.
    top_lines: list[str] = []
    depth = 0
    for raw_line in p_inner.splitlines():
        line = raw_line.strip()
        if depth == 0 and line and "{" not in line and "}" not in line:
            top_lines.append(line)
        depth += raw_line.count("{") - raw_line.count("}")
    found: list[int] = []
    for line in top_lines:
        if line.startswith("id:"):
            raw = line[3:].strip()
            if not raw or any(ch.isspace() for ch in raw) or not _STRICT_UINT_RE.match(raw):
                return None, "invalid_entity_id"
            found.append(int(raw))
    if len(found) == 0:
        return None, "missing_entity_id"
    if len(found) > 1:
        return None, "ambiguous_entity_id"
    return found[0], None


def parse_pose_v_strict(
    block: str,
    target_name: str = "alpha",
    quat_norm_tol: float = 0.02,
) -> tuple[dict[str, Any] | None, str]:
    """Parse one complete `gz.msgs.Pose_V` text block strictly.

    Returns (record_dict, "ok") or (None, explicit_error_code).
    """
    if not block or not block.strip():
        return None, "empty_message"

    # Reject truncated overall message (unbalanced braces anywhere)
    depth = 0
    for ch in block:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return None, "unbalanced_closing_brace"
    if depth != 0:
        return None, "truncated_message"

    # Header & exact integer nanosecond timestamp (protobuf3 omits sec=0 or nsec=0!)
    hdr_found, hdr_inner = _extract_subblock(block, "header")
    if not hdr_found or hdr_inner is None:
        return None, "missing_header"
    st_found, st_inner = _extract_subblock(hdr_inner, "stamp")
    if not st_found or st_inner is None:
        return None, "missing_timestamp"

    stamp_ns, st_err = _parse_stamp_block(st_inner)
    if st_err is not None or stamp_ns is None:
        return None, st_err or "missing_timestamp"

    # Extract ALL top-level `pose { ... }` blocks and match EXACT target entity name
    matches: list[dict[str, Any]] = []
    pos_cursor = 0
    while True:
        m = re.search(r"^pose\s*\{", block[pos_cursor:], re.MULTILINE)
        if not m:
            break
        brace_idx = pos_cursor + m.end() - 1
        p_inner, end_idx = _extract_balanced_block(block, brace_idx)
        if p_inner is None:
            return None, "truncated_pose_block"
        pos_cursor = end_idx + 1

        nm_m = _NAME_LINE_RE.search(p_inner)
        if not nm_m or nm_m.group(1) != target_name:
            continue

        entity_id, id_err = _parse_entity_id(p_inner)
        if id_err is not None or entity_id is None:
            return None, id_err or "missing_entity_id"

        pf, p_txt = _extract_subblock(p_inner, "position")
        if not pf or p_txt is None:
            return None, "missing_position_block"
        p_vals, p_err = _parse_vector_block(p_txt, ("x", "y", "z"))
        if p_err is not None or p_vals is None:
            return None, f"position_{p_err}"

        of, o_txt = _extract_subblock(p_inner, "orientation")
        if not of or o_txt is None:
            return None, "missing_orientation_block"
        o_vals, o_err = _parse_vector_block(o_txt, ("x", "y", "z", "w"))
        if o_err is not None or o_vals is None:
            return None, f"orientation_{o_err}"

        qnorm = math.sqrt(o_vals["x"] ** 2 + o_vals["y"] ** 2 + o_vals["z"] ** 2 + o_vals["w"] ** 2)
        if not math.isfinite(qnorm) or abs(qnorm - 1.0) > quat_norm_tol:
            return None, "invalid_quaternion_norm"

        # Normalize only AFTER verifying norm within tolerance
        qx, qy, qz, qw = o_vals["x"] / qnorm, o_vals["y"] / qnorm, o_vals["z"] / qnorm, o_vals["w"] / qnorm
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        matches.append({
            "name": target_name,
            "entity_id": entity_id,
            "stamp_ns": stamp_ns,
            "src_sim_s": stamp_ns * 1e-9,
            "x": p_vals["x"],
            "y": p_vals["y"],
            "z": p_vals["z"],
            "qx": qx,
            "qy": qy,
            "qz": qz,
            "qw": qw,
            "yaw": yaw,
            "qnorm_raw": qnorm,
        })

    if len(matches) == 0:
        return None, "entity_not_found"
    if len(matches) > 1:
        return None, "ambiguous_duplicate_entity"
    return matches[0], "ok"


class StrictGzPoseObserver:
    """Thread-safe evaluation-only source-stamped chassis observer using parse_pose_v_strict."""

    def __init__(
        self,
        topic: str = "/world/thar_desert/dynamic_pose/info",
        entity_name: str = "alpha",
        raw_jsonl_path: Path | str | None = None,
    ):
        self.topic = topic
        self.entity_name = entity_name
        self.raw_jsonl_path = Path(raw_jsonl_path) if raw_jsonl_path is not None else None
        self._raw_fh = None
        if self.raw_jsonl_path is not None:
            self.raw_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._raw_fh = self.raw_jsonl_path.open("a", encoding="utf-8")
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = False
        self.lock = threading.Lock()
        self.samples: list[dict[str, Any]] = []
        self.reject_counts: dict[str, int] = {}
        self.dup_src_ns = 0
        self.rev_src_ns = 0
        self.despawn_count = 0
        self.respawn_count = 0
        self.observer_exited_unexpectedly = False
        self._entity_present_prev = False
        self._last_entity_id: int | None = None
        self._last_stamp_ns: int | None = None
        self.latest_sample: dict[str, Any] | None = None
        self.latest_recv_wall_s: float | None = None
        self.recv_seq: int = 0
        self.eval_freeze = False
        self.eval_drop = False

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
                self._ingest_block("".join(buf))
                buf = [line]
            else:
                buf.append(line)
        if buf and not self._stop:
            self._ingest_block("".join(buf))
        if not self._stop and self._proc.poll() not in (None, 0):
            with self.lock:
                self.observer_exited_unexpectedly = True

    def _ingest_block(self, block: str):
        rec, status = parse_pose_v_strict(block, self.entity_name)
        now_w = time.monotonic()
        with self.lock:
            if rec is None:
                self.reject_counts[status] = self.reject_counts.get(status, 0) + 1
                if status == "entity_not_found" and self._entity_present_prev:
                    self.despawn_count += 1
                    self._entity_present_prev = False
                return
            if self._last_entity_id is not None and rec["entity_id"] != self._last_entity_id:
                self.respawn_count += 1
            elif not self._entity_present_prev and self.despawn_count > 0:
                self.respawn_count += 1
            self._entity_present_prev = True
            self._last_entity_id = rec["entity_id"]

            if self.eval_drop:
                return
            if self.eval_freeze and self.latest_sample is not None:
                return

            sns = rec["stamp_ns"]
            ts_anomaly = "ok"
            if self._last_stamp_ns is not None:
                if sns == self._last_stamp_ns:
                    self.dup_src_ns += 1
                    ts_anomaly = "duplicate"
                elif sns < self._last_stamp_ns:
                    self.rev_src_ns += 1
                    ts_anomaly = "reversed"
            self._last_stamp_ns = sns
            self.recv_seq += 1
            rec["recv_wall_s"] = now_w
            rec["seq"] = self.recv_seq
            rec["ts_anomaly"] = ts_anomaly
            self.latest_sample = rec
            self.latest_recv_wall_s = now_w
            self.samples.append(rec)
            if self._raw_fh is not None:
                self._raw_fh.write(json.dumps(rec) + "\n")
                self._raw_fh.flush()

    def save_samples_jsonl(self, path: Path | str) -> int:
        """Persist all retained parsed source-stamped samples locally as JSONL."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            n = len(self.samples)
            out.write_text(
                "".join(json.dumps(s) + "\n" for s in self.samples),
                encoding="utf-8",
            )
        return n

    def kill_observer_process(self):
        """For isolated B4 observer-process-interruption testing ONLY."""
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait(timeout=2.0)
            with self.lock:
                self.observer_exited_unexpectedly = True

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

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
        if self._raw_fh is not None:
            try:
                self._raw_fh.close()
            except Exception:
                pass
            self._raw_fh = None

    def summary(self) -> dict[str, Any]:
        with self.lock:
            n = len(self.samples)
            if n < 2:
                return {
                    "topic": self.topic, "entity": self.entity_name, "samples": n,
                    "rate_hz": None, "dup_src_ns": self.dup_src_ns, "rev_src_ns": self.rev_src_ns,
                    "reject_counts": dict(self.reject_counts),
                    "despawn_count": self.despawn_count, "respawn_count": self.respawn_count,
                    "observer_exited_unexpectedly": self.observer_exited_unexpectedly,
                }
            dt_ns = self.samples[-1]["stamp_ns"] - self.samples[0]["stamp_ns"]
            dt_s = dt_ns * 1e-9
            gaps_ms = [(self.samples[i]["stamp_ns"] - self.samples[i - 1]["stamp_ns"]) * 1e-6 for i in range(1, n)]
            pos_gaps = [g for g in gaps_ms if g > 0]
            return {
                "topic": self.topic, "entity": self.entity_name, "samples": n,
                "src_span_s": round(dt_s, 6),
                "rate_hz": round((n - 1) / dt_s, 3) if dt_s > 0 else None,
                "median_gap_ms": round(sorted(pos_gaps)[len(pos_gaps) // 2], 3) if pos_gaps else None,
                "max_gap_ms": round(max(pos_gaps), 3) if pos_gaps else None,
                "dup_src_ns": self.dup_src_ns, "rev_src_ns": self.rev_src_ns,
                "reject_counts": dict(self.reject_counts),
                "despawn_count": self.despawn_count, "respawn_count": self.respawn_count,
                "observer_exited_unexpectedly": self.observer_exited_unexpectedly,
                "first_stamp_ns": self.samples[0]["stamp_ns"],
                "last_stamp_ns": self.samples[-1]["stamp_ns"],
            }
