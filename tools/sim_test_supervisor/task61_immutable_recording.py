#!/usr/bin/env python3
"""Task 61 P1: Immutable experimental recording representations & integrity ledger.

NEVER overwrites raw input files! Maintains separate representations:
  1. Original acquisition order (raw untouched file + SHA-256)
  2. Timestamp-sorted derived data (stable mergesort, integer-ns stamps)
  3. Deduplicated analytical data (strictly increasing integer-ns stamps)

Explicitly distinguishes unavailable telemetry (None) from zero.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_int_ns(rec: dict[str, Any]) -> int | None:
    sn = rec.get("stamp_ns")
    if isinstance(sn, int) and not isinstance(sn, bool):
        return sn
    if isinstance(sn, float) and math.isfinite(sn):
        return int(round(sn))
    ss = rec.get("src_sim_s")
    if isinstance(ss, (int, float)) and not isinstance(ss, bool) and math.isfinite(float(ss)):
        return int(round(float(ss) * 1e9))
    return None


def analyze_and_derive_pose_records(
    raw_path: Path,
    *,
    derived_dir: Path | None = None,
    gap_threshold_ns: int = 1_000_000_000,
) -> dict[str, Any]:
    """Read raw pose JSONL without mutating it; compute full integrity audit & optional derived copies."""
    if not raw_path.exists():
        return {"available": False, "path": raw_path.name, "raw_sha256": None, "original_count": None}
    raw_sha = sha256_file(raw_path)
    raw_rows: list[dict[str, Any]] = []
    rejected_parse = 0
    for ln in raw_path.read_text().splitlines():
        if not ln.strip():
            continue
        try:
            raw_rows.append(json.loads(ln))
        except Exception:
            rejected_parse += 1

    orig_count = len(raw_rows)
    missing_ts = 0
    rejected_nonfinite = 0
    valid_acq: list[tuple[int, int, dict[str, Any]]] = []  # (acq_idx, stamp_ns, row)
    for i, r in enumerate(raw_rows):
        ts = _to_int_ns(r)
        if ts is None:
            missing_ts += 1
            continue
        if not all(isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) and math.isfinite(float(r[k])) for k in ("x", "y")):
            rejected_nonfinite += 1
            continue
        valid_acq.append((i, ts, r))

    reversed_ts = 0
    seen_ts: set[int] = set()
    dup_ts = 0
    for k, item in enumerate(valid_acq):
        cur_t = item[1]
        if cur_t in seen_ts:
            dup_ts += 1
        seen_ts.add(cur_t)
        if k > 0 and cur_t < valid_acq[k - 1][1]:
            reversed_ts += 1

    # Derived representation 2: stable timestamp-sorted
    sorted_acq = sorted(valid_acq, key=lambda x: (x[1], x[0]))
    reordered = sum(1 for k, item in enumerate(sorted_acq) if item[0] != valid_acq[k][0])

    # Derived representation 3: deduplicated strictly increasing integer-ns
    dedup: list[tuple[int, int, dict[str, Any]]] = []
    for item in sorted_acq:
        if not dedup or item[1] > dedup[-1][1]:
            dedup.append(item)

    max_gap_ns = 0
    gaps_over_thresh = 0
    for k in range(1, len(dedup)):
        dt = dedup[k][1] - dedup[k - 1][1]
        if dt > max_gap_ns:
            max_gap_ns = dt
        if dt > gap_threshold_ns:
            gaps_over_thresh += 1

    sorted_sha = None
    dedup_sha = None
    if derived_dir is not None:
        derived_dir.mkdir(parents=True, exist_ok=True)
        sp = derived_dir / f"{raw_path.stem}.sorted.jsonl"
        dp = derived_dir / f"{raw_path.stem}.dedup.jsonl"
        sp.write_text("".join(json.dumps(x[2]) + "\n" for x in sorted_acq))
        dp.write_text("".join(json.dumps(x[2]) + "\n" for x in dedup))
        sorted_sha = sha256_file(sp)
        dedup_sha = sha256_file(dp)

    return {
        "available": True,
        "path": raw_path.name,
        "raw_sha256": raw_sha,
        "sorted_sha256": sorted_sha,
        "dedup_sha256": dedup_sha,
        "original_count": orig_count,
        "valid_count": len(valid_acq),
        "sorted_count": len(sorted_acq),
        "dedup_count": len(dedup),
        "duplicate_timestamps": dup_ts,
        "reversed_timestamps": reversed_ts,
        "missing_timestamps": missing_ts,
        "reordered_samples": reordered,
        "rejected_samples": rejected_parse + rejected_nonfinite,
        "max_gap_s": round(max_gap_ns * 1e-9, 6) if len(dedup) >= 2 else None,
        "gaps_over_1s": gaps_over_thresh,
        "first_stamp_ns": dedup[0][1] if dedup else None,
        "last_stamp_ns": dedup[-1][1] if dedup else None,
        "acquisition_order_preserved": True,
    }


def write_immutable_npz_scans(
    raw_path: Path,
    *,
    returns_xy: np.ndarray,
    offsets: np.ndarray,
    stamps_ns: np.ndarray,
    sensor_xy_yaw: np.ndarray,
    tf_modes: np.ndarray,
    valid: np.ndarray,
    write_sorted_copy: bool = True,
) -> dict[str, Any]:
    """Write untouched raw NPZ in acquisition order AND optional separate .sorted.npz + manifest.

    Fixes Task 60 P0.4: raw acquisition order is NEVER overwritten!
    """
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable raw archive: {raw_path}")
    st_ns = np.asarray(stamps_ns, dtype=np.int64)
    np.savez_compressed(
        raw_path,
        returns_xy=returns_xy,
        offsets=offsets,
        stamps=st_ns.astype(np.float64) * 1e-9,
        stamps_ns=st_ns,
        sensor_xy_yaw=sensor_xy_yaw,
        tf_modes=tf_modes,
        valid=valid,
    )
    raw_sha = sha256_file(raw_path)
    rev = int(np.sum(np.diff(st_ns) < 0)) if len(st_ns) >= 2 else 0
    dup = int(np.sum(np.diff(st_ns) == 0)) if len(st_ns) >= 2 else 0

    sorted_path = None
    sorted_sha = None
    reordered = 0
    if write_sorted_copy:
        sorted_path = raw_path.with_name(raw_path.stem + ".sorted.npz")
        order = np.argsort(st_ns, kind="mergesort")
        reordered = int(np.sum(order != np.arange(len(st_ns))))
        parts = []
        new_offs = [0]
        for idx in order:
            seg = returns_xy[int(offsets[idx]):int(offsets[idx + 1])]
            parts.append(seg)
            new_offs.append(new_offs[-1] + len(seg))
        new_rxy = np.concatenate(parts, axis=0) if parts else np.zeros((0, 2), dtype=returns_xy.dtype)
        s_ns = st_ns[order]
        np.savez_compressed(
            sorted_path,
            returns_xy=new_rxy,
            offsets=np.asarray(new_offs, dtype=np.int64),
            stamps=s_ns.astype(np.float64) * 1e-9,
            stamps_ns=s_ns,
            sensor_xy_yaw=sensor_xy_yaw[order],
            tf_modes=tf_modes[order],
            valid=valid[order],
        )
        sorted_sha = sha256_file(sorted_path)

    manifest = {
        "raw_file": raw_path.name,
        "raw_sha256": raw_sha,
        "sorted_file": sorted_path.name if sorted_path else None,
        "sorted_sha256": sorted_sha,
        "original_count": int(len(st_ns)),
        "reversed_timestamps": rev,
        "duplicate_timestamps": dup,
        "reordered_samples": reordered,
        "acquisition_order_preserved": True,
    }
    raw_path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
