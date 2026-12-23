#!/usr/bin/env python3
"""Task 35 P1 & P5: Full 2,083-contact exact point-to-triangle reconciliation +
safe stationary natural-object viewpoint discovery from the original baked_world GLB.

Read-only with respect to `terrain_with_vegetation.glb` and all historical datasets.
Uses exact world transform Rx(1.57 rad) matching `thar_desert.sdf`.
"""

from __future__ import annotations

import json
import math
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))
from task33_glb_audit import GLB_DEFAULT, classify_material  # noqa: E402

OUT_DIR = REPO / "docs/validation/task35_natural_obstacle_perception_audit"
CONTACT_SUCC = REPO / "docs/validation/task33_natural_obstacles_and_watchdog_integrity/contact_t33_contact_succulent.raw.txt"
CONTACT_SAND = REPO / "docs/validation/task33_natural_obstacles_and_watchdog_integrity/contact_t33_contact_pos.raw.txt"
GLB_AUDIT_T33 = REPO / "docs/validation/task33_natural_obstacles_and_watchdog_integrity/glb_3d_audit.json"

# Exact Rx(1.57 rad) transform from thar_desert.sdf
_CR, _SR = math.cos(1.57), math.sin(1.57)
_ROT = np.array([[1.0, 0.0, 0.0], [0.0, _CR, -_SR], [0.0, _SR, _CR]], dtype=np.float64)


def _extract_balanced_block(text: str, start_brace: int) -> tuple[str | None, int]:
    depth = 0
    for i in range(start_brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start_brace + 1 : i], i
    return None, -1


def parse_contact_positions(raw_path: Path) -> dict[str, Any]:
    """Parse ALL contact positions, unique stamps, and collision entity pairs from raw gz log."""
    txt = raw_path.read_text(encoding="utf-8", errors="replace")
    positions: list[list[float]] = []
    col_pairs: dict[str, int] = {}
    stamps_ns: set[int] = set()
    block_count = 0
    cursor = 0
    while True:
        m = re.search(r"^contact\s*\{", txt[cursor:], re.MULTILINE)
        if not m:
            break
        b_idx = cursor + m.end() - 1
        inner, end_idx = _extract_balanced_block(txt, b_idx)
        if inner is None:
            break
        cursor = end_idx + 1
        block_count += 1
        c1_m = re.search(r'collision1\s*\{[^}]*name:\s*"([^"]+)"', inner, re.DOTALL)
        c2_m = re.search(r'collision2\s*\{[^}]*name:\s*"([^"]+)"', inner, re.DOTALL)
        pair_key = f"{c1_m.group(1) if c1_m else 'MISSING'} || {c2_m.group(1) if c2_m else 'MISSING'}"
        col_pairs[pair_key] = col_pairs.get(pair_key, 0) + 1
        st_m = re.search(r"stamp\s*\{([^}]*)\}", inner)
        if st_m:
            sm = re.search(r"^\s*sec:\s*(\d+)\s*$", st_m.group(1), re.MULTILINE)
            nm = re.search(r"^\s*nsec:\s*(\d+)\s*$", st_m.group(1), re.MULTILINE)
            sec = int(sm.group(1)) if sm else 0
            nsec = int(nm.group(1)) if nm else 0
            stamps_ns.add(sec * 1_000_000_000 + nsec)
        for pm in re.finditer(r"position\s*\{([^}]*)\}", inner):
            ptxt = pm.group(1)
            xm = re.search(r"^\s*x:\s*([-+eE0-9.]+)\s*$", ptxt, re.MULTILINE)
            ym = re.search(r"^\s*y:\s*([-+eE0-9.]+)\s*$", ptxt, re.MULTILINE)
            zm = re.search(r"^\s*z:\s*([-+eE0-9.]+)\s*$", ptxt, re.MULTILINE)
            if xm and ym and zm:
                positions.append([float(xm.group(1)), float(ym.group(1)), float(zm.group(1))])
    arr = np.asarray(positions, dtype=np.float64) if positions else np.zeros((0, 3), dtype=np.float64)
    return {
        "file": str(raw_path.relative_to(REPO)),
        "contact_blocks": block_count,
        "unique_stamps": len(stamps_ns),
        "position_count": int(arr.shape[0]),
        "collision_pairs": col_pairs,
        "positions": arr,
    }


def _points_to_tris_min_dist(pts: np.ndarray, tris: np.ndarray, chunk_pts: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Exact minimum Euclidean distance from each point (N,3) to any triangle (M,3,3).

    Uses Ericson (Real-Time Collision Detection §5.1.5) closest-point-on-triangle in NumPy.
    Returns (min_dist (N,), nearest_tri_idx (N,)).
    """
    n = pts.shape[0]
    m = tris.shape[0]
    if n == 0 or m == 0:
        return np.full(n, np.inf, dtype=np.float64), np.full(n, -1, dtype=np.int64)
    a = tris[:, 0, :]  # (M,3)
    b = tris[:, 1, :]
    c = tris[:, 2, :]
    ab = b - a
    ac = c - a
    # Precompute dot products independent of query point
    d_abab = np.sum(ab * ab, axis=1)
    d_abac = np.sum(ab * ac, axis=1)
    d_acac = np.sum(ac * ac, axis=1)

    min_d2 = np.full(n, np.inf, dtype=np.float64)
    best_idx = np.full(n, -1, dtype=np.int64)

    for s in range(0, n, chunk_pts):
        p = pts[s : s + chunk_pts]  # (K,3)
        k = p.shape[0]
        # Process triangles in chunks to keep RAM tiny
        for ts in range(0, m, 2048):
            te = min(m, ts + 2048)
            aa = a[ts:te]
            bb = b[ts:te]
            cc = c[ts:te]
            eab = ab[ts:te]
            eac = ac[ts:te]
            # (K, T, 3)
            ap = p[:, None, :] - aa[None, :, :]
            bp = p[:, None, :] - bb[None, :, :]
            cp = p[:, None, :] - cc[None, :, :]

            d1 = np.sum(eab[None, :, :] * ap, axis=2)
            d2 = np.sum(eac[None, :, :] * ap, axis=2)
            d3 = np.sum(eab[None, :, :] * bp, axis=2)
            d4 = np.sum(eac[None, :, :] * bp, axis=2)
            d5 = np.sum(eab[None, :, :] * cp, axis=2)
            d6 = np.sum(eac[None, :, :] * cp, axis=2)

            vc = d1 * d4 - d3 * d2
            vb = d5 * d2 - d1 * d6
            va = d3 * d6 - d5 * d4

            # Initialize closest points inside triangle (barycentric)
            denom = va + vb + vc
            safe_denom = np.where(np.abs(denom) > 1e-24, denom, 1.0)
            v_bar = vb / safe_denom
            w_bar = vc / safe_denom
            closest = aa[None, :, :] + eab[None, :, :] * v_bar[:, :, None] + eac[None, :, :] * w_bar[:, :, None]

            # Region: edge BC (va <= 0 & d4-d3 >= 0 & d5-d6 >= 0)
            m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
            if np.any(m_bc):
                ebc = cc - bb
                denom_bc = (d4 - d3) + (d5 - d6)
                t_bc = np.where(denom_bc > 1e-24, (d4 - d3) / np.where(denom_bc > 1e-24, denom_bc, 1.0), 0.0)
                t_bc = np.clip(t_bc, 0.0, 1.0)
                c_bc = bb[None, :, :] + ebc[None, :, :] * t_bc[:, :, None]
                closest = np.where(m_bc[:, :, None], c_bc, closest)

            # Region: edge AC (vb <= 0 & d2 >= 0 & d6 <= 0)
            m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
            if np.any(m_ac):
                denom_ac = d2 - d6
                t_ac = np.where(denom_ac > 1e-24, d2 / np.where(denom_ac > 1e-24, denom_ac, 1.0), 0.0)
                t_ac = np.clip(t_ac, 0.0, 1.0)
                c_ac = aa[None, :, :] + eac[None, :, :] * t_ac[:, :, None]
                closest = np.where(m_ac[:, :, None], c_ac, closest)

            # Region: edge AB (vc <= 0 & d1 >= 0 & d3 <= 0)
            m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
            if np.any(m_ab):
                denom_ab = d1 - d3
                t_ab = np.where(denom_ab > 1e-24, d1 / np.where(denom_ab > 1e-24, denom_ab, 1.0), 0.0)
                t_ab = np.clip(t_ab, 0.0, 1.0)
                c_ab = aa[None, :, :] + eab[None, :, :] * t_ab[:, :, None]
                closest = np.where(m_ab[:, :, None], c_ab, closest)

            # Vertex regions override
            m_c = (d6 >= 0.0) & (d5 <= d6)
            if np.any(m_c):
                closest = np.where(m_c[:, :, None], cc[None, :, :], closest)
            m_b = (d3 >= 0.0) & (d4 <= d3)
            if np.any(m_b):
                closest = np.where(m_b[:, :, None], bb[None, :, :], closest)
            m_a = (d1 <= 0.0) & (d2 <= 0.0)
            if np.any(m_a):
                closest = np.where(m_a[:, :, None], aa[None, :, :], closest)

            diff = p[:, None, :] - closest
            d2_mat = np.sum(diff * diff, axis=2)  # (K, T)
            loc_idx = np.argmin(d2_mat, axis=1)
            loc_d2 = d2_mat[np.arange(k), loc_idx]
            upd = loc_d2 < min_d2[s : s + k]
            min_d2[s : s + k] = np.where(upd, loc_d2, min_d2[s : s + k])
            best_idx[s : s + k] = np.where(upd, ts + loc_idx, best_idx[s : s + k])

    return np.sqrt(np.maximum(min_d2, 0.0)), best_idx


def stream_glb_contact_and_sand(succ_pts: np.ndarray, sand_pts: np.ndarray) -> dict[str, Any]:
    """Single streaming pass over terrain_with_vegetation.glb extracting:
      - ALL triangles near succ_pts bbox (+/- 2.0 m XY) grouped by material category
      - ALL triangles near sand_pts bbox (+/- 2.0 m XY) grouped by material category
      - Coarse sand elevation & slope grid (5 m bins over [-150, 150] x [-150, 150])
      - Per-category coarse obstacle occupancy grid (2 m bins) for safe viewpoint selection
    """
    t0 = time.monotonic()
    with GLB_DEFAULT.open("rb") as f:
        magic, version, total_len = struct.unpack("<4sII", f.read(12))
        j_len, j_type = struct.unpack("<II", f.read(8))
        gltf = json.loads(f.read(j_len).decode("utf-8"))
        b_len, b_type = struct.unpack("<II", f.read(8))
        bin_start = f.tell()

        accessors = gltf["accessors"]
        buffer_views = gltf["bufferViews"]
        materials = gltf["materials"]
        mesh = gltf["meshes"][0]

        def acc_info(idx: int):
            a = accessors[idx]
            bv = buffer_views[a["bufferView"]]
            return bin_start + bv.get("byteOffset", 0) + a.get("byteOffset", 0), int(a["count"]), int(a["componentType"])

        def read_xyz(idx: int, start_i: int, cnt: int) -> np.ndarray:
            off, total, ctype = acc_info(idx)
            f.seek(off + start_i * 12)
            raw = f.read(cnt * 12)
            return np.frombuffer(raw, dtype="<f4").reshape(-1, 3).astype(np.float64)

        # Bounding boxes in world frame (XY)
        def bbox_xy(pts, pad=2.0):
            return (float(pts[:, 0].min() - pad), float(pts[:, 0].max() + pad),
                    float(pts[:, 1].min() - pad), float(pts[:, 1].max() + pad))

        sb = bbox_xy(succ_pts, 2.0)
        zb = bbox_xy(sand_pts, 2.0)

        succ_tris_by_cat: dict[str, list[np.ndarray]] = {}
        sand_tris_by_cat: dict[str, list[np.ndarray]] = {}
        sand_grid_z: dict[tuple[int, int], list[float]] = {}
        # 2 m cell occupancy of NON-sand geometry in [-120, 120] x [-120, 120]
        obs_cells: dict[tuple[int, int], set[str]] = {}
        # Save sample triangle centroids per category inside [-110, 110]
        cat_centroids: dict[str, list[list[float]]] = {}
        tri_counts: dict[str, int] = {}

        # Read triangle batches via index buffer
        for p_idx, prim in enumerate(mesh["primitives"]):
            mat_name = materials[prim["material"]]["name"]
            cat = classify_material(mat_name)
            pos_acc = prim["attributes"]["POSITION"]
            idx_acc = prim["indices"]
            idx_off, idx_cnt, idx_ctype = acc_info(idx_acc)
            # Load vertex positions only for this primitive if manageable, else chunked by index
            pos_off, pos_cnt, _ = acc_info(pos_acc)
            is_sand = (cat == "desert_sand")
            n_tris = idx_cnt // 3
            tri_counts[cat] = tri_counts.get(cat, 0) + n_tris

            # Read primitive positions
            f.seek(pos_off)
            pos_local = np.frombuffer(f.read(pos_cnt * 12), dtype="<f4").reshape(-1, 3).astype(np.float64)
            # Transform to world: v_w = v_local @ _ROT.T
            pos_w = pos_local @ _ROT.T
            del pos_local

            # Process indices in chunks of 100k triangles
            dt = np.dtype("<u4") if idx_ctype == 5125 else np.dtype("<u2")
            isz = dt.itemsize
            chunk_t = 150_000
            for t_start in range(0, n_tris, chunk_t):
                nt = min(chunk_t, n_tris - t_start)
                f.seek(idx_off + t_start * 3 * isz)
                inds = np.frombuffer(f.read(nt * 3 * isz), dtype=dt).reshape(-1, 3)
                v0 = pos_w[inds[:, 0]]
                v1 = pos_w[inds[:, 1]]
                v2 = pos_w[inds[:, 2]]
                cx = (v0[:, 0] + v1[:, 0] + v2[:, 0]) / 3.0
                cy = (v0[:, 1] + v1[:, 1] + v2[:, 1]) / 3.0
                cz = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0

                # Succulent probe box
                m_s = (
                    (np.maximum.reduce([v0[:, 0], v1[:, 0], v2[:, 0]]) >= sb[0])
                    & (np.minimum.reduce([v0[:, 0], v1[:, 0], v2[:, 0]]) <= sb[1])
                    & (np.maximum.reduce([v0[:, 1], v1[:, 1], v2[:, 1]]) >= sb[2])
                    & (np.minimum.reduce([v0[:, 1], v1[:, 1], v2[:, 1]]) <= sb[3])
                )
                if np.any(m_s):
                    t_arr = np.stack([v0[m_s], v1[m_s], v2[m_s]], axis=1)
                    succ_tris_by_cat.setdefault(cat, []).append(t_arr)

                # Sand drop probe box
                m_z = (
                    (np.maximum.reduce([v0[:, 0], v1[:, 0], v2[:, 0]]) >= zb[0])
                    & (np.minimum.reduce([v0[:, 0], v1[:, 0], v2[:, 0]]) <= zb[1])
                    & (np.maximum.reduce([v0[:, 1], v1[:, 1], v2[:, 1]]) >= zb[2])
                    & (np.minimum.reduce([v0[:, 1], v1[:, 1], v2[:, 1]]) <= zb[3])
                )
                if np.any(m_z):
                    t_arr = np.stack([v0[m_z], v1[m_z], v2[m_z]], axis=1)
                    sand_tris_by_cat.setdefault(cat, []).append(t_arr)

                # Build coarse grids for safe viewpoint selection inside [-120, 120]
                in_roi = (cx >= -120.0) & (cx <= 120.0) & (cy >= -120.0) & (cy <= 120.0)
                if is_sand:
                    step = max(1, int(nt // 20_000))
                    idxs = np.nonzero(in_roi)[0][::step]
                    for ii in idxs:
                        gk = (int(math.floor(cx[ii] / 4.0)), int(math.floor(cy[ii] / 4.0)))
                        lst = sand_grid_z.setdefault(gk, [])
                        if len(lst) < 5:
                            lst.append(float(cz[ii]))
                else:
                    # Subsample to populate 2 m obstacle occupancy cleanly & fast
                    step = max(1, int(nt // 25_000))
                    idxs = np.nonzero(in_roi)[0][::step]
                    for ii in idxs:
                        ck = (int(math.floor(cx[ii] / 2.0)), int(math.floor(cy[ii] / 2.0)))
                        obs_cells.setdefault(ck, set()).add(cat)
                    if len(cat_centroids.get(cat, [])) < 300 and len(idxs) > 0:
                        pick = idxs[:: max(1, len(idxs) // 40)]
                        dst = cat_centroids.setdefault(cat, [])
                        for ii in pick:
                            if len(dst) < 300:
                                dst.append([round(float(cx[ii]), 2), round(float(cy[ii]), 2), round(float(cz[ii]), 2)])
            del pos_w

    elapsed = time.monotonic() - t0
    print(f"GLB streaming pass finished in {elapsed:.1f}s")

    # Concatenate contact-region triangles
    succ_mats = {k: np.concatenate(v, axis=0) for k, v in succ_tris_by_cat.items()}
    sand_mats = {k: np.concatenate(v, axis=0) for k, v in sand_tris_by_cat.items()}

    # Compute exact point-to-triangle distance for ALL 2,083 succulent-probe contacts!
    def eval_probe(name: str, pts: np.ndarray, mat_tris: dict[str, np.ndarray]):
        cat_dists: dict[str, np.ndarray] = {}
        cat_summary: dict[str, Any] = {}
        for cat, tris in sorted(mat_tris.items()):
            ds, _ = _points_to_tris_min_dist(pts, tris)
            cat_dists[cat] = ds
            cat_summary[cat] = {
                "triangles_in_bbox": int(tris.shape[0]),
                "min_dist_m": round(float(ds.min()), 6),
                "median_dist_m": round(float(np.median(ds)), 6),
                "p95_dist_m": round(float(np.percentile(ds, 95)), 6),
                "max_dist_m": round(float(ds.max()), 6),
                "within_1cm_count": int(np.sum(ds <= 0.01)),
                "within_5cm_count": int(np.sum(ds <= 0.05)),
            }
        cats = sorted(cat_dists.keys())
        mat = np.stack([cat_dists[c] for c in cats], axis=1)  # (N, C)
        winners = np.argmin(mat, axis=1)
        winner_counts = {cats[i]: int(np.sum(winners == i)) for i in range(len(cats))}
        # Also specifically compare desert_sand vs succulents if present
        sand_vs_succ = None
        if "desert_sand" in cat_dists and "succulents" in cat_dists:
            ds = cat_dists["desert_sand"]
            dc = cat_dists["succulents"]
            sand_vs_succ = {
                "closer_to_sand_count": int(np.sum(ds < dc)),
                "closer_to_succulent_count": int(np.sum(dc < ds)),
                "tied_count": int(np.sum(ds == dc)),
                "sand_median_m": round(float(np.median(ds)), 6),
                "sand_max_m": round(float(ds.max()), 6),
                "succulent_min_m": round(float(dc.min()), 6),
                "succulent_median_m": round(float(np.median(dc)), 6),
                "succulent_max_m": round(float(dc.max()), 6),
            }
        return {
            "probe": name,
            "total_positions_evaluated": int(pts.shape[0]),
            "z_min_m": round(float(pts[:, 2].min()), 6),
            "z_max_m": round(float(pts[:, 2].max()), 6),
            "closest_category_counts": winner_counts,
            "per_category_distances": cat_summary,
            "sand_vs_succulent": sand_vs_succ,
        }

    succ_eval = eval_probe("t33_contact_succulent", succ_pts, succ_mats)
    sand_eval = eval_probe("t33_contact_pos", sand_pts, sand_mats)

    # Find safe stationary viewpoints for N0..N7!
    sand_z_map = {k: float(np.median(v)) for k, v in sand_grid_z.items()}

    def is_clear_spot(x: float, y: float, min_obs_dist_m: float = 3.0) -> tuple[bool, float | None, float | None]:
        gk = (int(math.floor(x / 4.0)), int(math.floor(y / 4.0)))
        if gk not in sand_z_map:
            return False, None, None
        zc = sand_z_map[gk]
        # Estimate slope from neighboring 4m sand cells
        gx, gy = gk
        zx_p, zx_m = sand_z_map.get((gx + 1, gy)), sand_z_map.get((gx - 1, gy))
        zy_p, zy_m = sand_z_map.get((gx, gy + 1)), sand_z_map.get((gx, gy - 1))
        if None in (zx_p, zx_m, zy_p, zy_m):
            return False, None, None
        dzdx = (zx_p - zx_m) / 8.0
        dzdy = (zy_p - zy_m) / 8.0
        slope_deg = math.degrees(math.atan(math.hypot(dzdx, dzdy)))
        # Check 2 m obstacle occupancy grid
        rad_cells = int(math.ceil(min_obs_dist_m / 2.0))
        cx, cy = int(math.floor(x / 2.0)), int(math.floor(y / 2.0))
        for dx in range(-rad_cells, rad_cells + 1):
            for dy in range(-rad_cells, rad_cells + 1):
                if (cx + dx, cy + dy) in obs_cells:
                    # Exact cell-center distance check
                    ccx = (cx + dx + 0.5) * 2.0
                    ccy = (cy + dy + 0.5) * 2.0
                    if math.hypot(ccx - x, ccy - y) < min_obs_dist_m:
                        return False, zc, slope_deg
        return True, zc, slope_deg

    def nearby_cats(x: float, y: float, r_min: float = 3.0, r_max: float = 16.0) -> dict[str, int]:
        counts: dict[str, int] = {}
        rc = int(math.ceil(r_max / 2.0))
        cx, cy = int(math.floor(x / 2.0)), int(math.floor(y / 2.0))
        for dx in range(-rc, rc + 1):
            for dy in range(-rc, rc + 1):
                cs = obs_cells.get((cx + dx, cy + dy))
                if not cs:
                    continue
                d = math.hypot((cx + dx + 0.5) * 2.0 - x, (cy + dy + 0.5) * 2.0 - y)
                if r_min <= d <= r_max:
                    for c in cs:
                        counts[c] = counts.get(c, 0) + 1
        return counts

    # Scan candidate clear sand spots on a 4 m grid inside [-90, 90] x [-90, 90]
    clear_spots = []
    for gx in range(-22, 23):
        for gy in range(-22, 23):
            x = (gx + 0.5) * 4.0
            y = (gy + 0.5) * 4.0
            ok, zc, sl = is_clear_spot(x, y, min_obs_dist_m=3.5)
            if ok and zc is not None and sl is not None:
                nc = nearby_cats(x, y, 3.5, 16.0)
                clear_spots.append((x, y, zc, sl, nc))

    def pick_best(name: str, desc: str, score_fn):
        best = None
        best_sc = -1e18
        for sp in clear_spots:
            sc = score_fn(*sp)
            if sc is not None and sc > best_sc:
                best_sc = sc
                best = sp
        if best is None:
            return {"id": name, "description": desc, "available": False}
        x, y, zc, sl, nc = best
        return {
            "id": name, "description": desc, "available": True,
            "x": round(x, 2), "y": round(y, 2), "sand_z": round(zc, 2),
            "slope_deg": round(sl, 2), "nearby_cats_3p5_to_16m": nc,
            "score": round(float(best_sc), 2),
        }

    viewpoints = [
        pick_best("N0_bare_sand", "Bare desert sand, flat, zero nearby non-sand",
                  lambda x, y, z, sl, nc: (100.0 - sl * 10.0 - sum(nc.values()) * 20.0) if (sl <= 6.0 and sum(nc.values()) == 0) else None),
        pick_best("N1_boulders", "Boulders/rocks dominating 3.5-16m ring",
                  lambda x, y, z, sl, nc: (nc.get("boulders_rocks", 0) * 5.0 - sum(v for k, v in nc.items() if k != "boulders_rocks")) if (sl <= 10.0 and nc.get("boulders_rocks", 0) >= 3) else None),
        pick_best("N2_bushes", "Bushes/shrubs dominating 3.5-16m ring",
                  lambda x, y, z, sl, nc: (nc.get("bushes_shrubs", 0) * 5.0 - sum(v for k, v in nc.items() if k != "bushes_shrubs")) if (sl <= 10.0 and nc.get("bushes_shrubs", 0) >= 2) else None),
        pick_best("N3_trees", "Dracaena trees dominating 3.5-16m ring",
                  lambda x, y, z, sl, nc: (nc.get("dracaena_trees", 0) * 5.0 - sum(v for k, v in nc.items() if k != "dracaena_trees")) if (sl <= 10.0 and nc.get("dracaena_trees", 0) >= 2) else None),
        pick_best("N4_succulents", "Succulents dominating 3.5-16m ring",
                  lambda x, y, z, sl, nc: (nc.get("succulents", 0) * 5.0 - sum(v for k, v in nc.items() if k != "succulents")) if (sl <= 10.0 and nc.get("succulents", 0) >= 2) else None),
        pick_best("N5_yucca_agave", "Yucca or agave in 3.5-16m ring",
                  lambda x, y, z, sl, nc: ((nc.get("yucca", 0) + nc.get("agave", 0)) * 5.0 - sum(v for k, v in nc.items() if k not in ("yucca", "agave"))) if (sl <= 10.0 and (nc.get("yucca", 0) + nc.get("agave", 0)) >= 1) else None),
        pick_best("N6_mixed_veg", "Mixed vegetation (>=3 non-sand categories)",
                  lambda x, y, z, sl, nc: (len(nc) * 10.0 + min(sum(nc.values()), 30)) if (sl <= 10.0 and len(nc) >= 3) else None),
        pick_best("N7_sloped_sand", "Naturally sloped bare terrain (minimal non-sand)",
                  lambda x, y, z, sl, nc: (sl * 4.0 - sum(nc.values()) * 5.0) if (8.0 <= sl <= 18.0 and sum(nc.values()) <= 2) else None),
    ]

    return {
        "glb_elapsed_s": round(elapsed, 2),
        "category_triangle_counts": tri_counts,
        "succulent_probe_full_reconciliation": succ_eval,
        "sand_probe_full_reconciliation": sand_eval,
        "clear_spots_found": len(clear_spots),
        "candidate_viewpoints": viewpoints,
        "cat_centroids_roi": cat_centroids,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    succ_parsed = parse_contact_positions(CONTACT_SUCC)
    sand_parsed = parse_contact_positions(CONTACT_SAND)
    print(f"Parsed succulent probe: {succ_parsed['position_count']} positions in {succ_parsed['contact_blocks']} blocks")
    print(f"Parsed sand probe:      {sand_parsed['position_count']} positions in {sand_parsed['contact_blocks']} blocks")

    res = stream_glb_contact_and_sand(succ_parsed["positions"], sand_parsed["positions"])
    # Attach contact metadata (without raw arrays)
    res["succulent_probe_meta"] = {k: v for k, v in succ_parsed.items() if k != "positions"}
    res["sand_probe_meta"] = {k: v for k, v in sand_parsed.items() if k != "positions"}

    out_path = OUT_DIR / "contact_full_reconciliation.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print("\n=== SUCCULENT PROBE FULL RECONCILIATION ===")
    print(json.dumps(res["succulent_probe_full_reconciliation"], indent=2))
    print("\n=== SAND PROBE FULL RECONCILIATION ===")
    print(json.dumps(res["sand_probe_full_reconciliation"], indent=2))
    print("\n=== SAFE NATURAL-OBJECT VIEWPOINTS ===")
    for vp in res["candidate_viewpoints"]:
        print(" ", json.dumps(vp))


if __name__ == "__main__":
    main()
