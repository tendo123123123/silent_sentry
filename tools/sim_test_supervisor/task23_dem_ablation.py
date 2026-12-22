#!/usr/bin/env python3
"""Task 23 P1: Production C++ DEMBuilderCore offline replay & single-factor ablation A-G.

Exports Task 22 raw_p1_scans/{ho_n2_slope,spawn} to SSDM binary format, executes the
actual compiled production `dem_replay_cli`, compares cell-for-cell against the Python
reconstruction, and tests whether max_submap_chunks=200 or distance dominates retention.
"""

from __future__ import annotations

import csv
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
T22 = REPO / "docs" / "validation" / "task22_dem_geometry_and_matching"
OUT = REPO / "docs" / "validation" / "task23_vertical_consistency_and_global_fusion"
SCRATCH = OUT / "_dem_replay"
DEM_CLI = REPO / "install" / "ugv_local_dem" / "lib" / "ugv_local_dem" / "dem_replay_cli"
GDEM_PATH = REPO / "install" / "bot_navigation" / "share" / "bot_navigation" / "maps" / "synthetic_dem.bin"


def load_gdem(path: Path) -> tuple[np.ndarray, float, float, float]:
    raw = path.read_bytes()
    cols, rows = struct.unpack_from("<II", raw, 0)
    data = np.frombuffer(raw, dtype=np.float32, offset=8).reshape((cols, rows)).T
    # Match TRNCore::load_global_dem with global_dem_flip_y=true
    data = np.flipud(data).copy()
    return data, 1.0, -450.0, -150.0


def sample_gdem(gdem: np.ndarray, ox: float, oy: float, res: float, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    rows, cols = gdem.shape
    fc = (gx - ox) / res
    fr = (gy - oy) / res
    out = np.full(gx.shape, np.nan, dtype=np.float64)
    ok = (fc >= 0) & (fr >= 0) & (fc < cols - 1) & (fr < rows - 1)
    gc = np.floor(fc[ok]).astype(int)
    gr = np.floor(fr[ok]).astype(int)
    ax = fc[ok] - gc
    ay = fr[ok] - gr
    out[ok] = (
        (1 - ax) * (1 - ay) * gdem[gr, gc]
        + ax * (1 - ay) * gdem[gr, gc + 1]
        + (1 - ax) * ay * gdem[gr + 1, gc]
        + ax * ay * gdem[gr + 1, gc + 1]
    )
    return out


def export_ssdm(meta_path: Path, npz_path: Path, out_bin: Path, z_mode: str, start_idx: int = 0) -> list[dict]:
    meta = json.loads(meta_path.read_text())
    scans = meta["scans"]
    clouds = np.load(npz_path)
    st = meta["sensor_tf"]["t"]
    stx, sty, stz = float(st[0]), float(st[1]), float(st[2])

    z_loc = [0.0]
    cum_d = [0.0]
    for i in range(1, len(scans)):
        dt = scans[i]["scan_stamp_s"] - scans[i - 1]["scan_stamp_s"]
        if dt <= 0 or dt > 5.0:
            dt = scans[i]["recv_sim_s"] - scans[i - 1]["recv_sim_s"]
        vx = 0.5 * (scans[i - 1]["terra"][4] + scans[i]["terra"][4]) if (scans[i]["terra"] and scans[i - 1]["terra"]) else 0.0
        pitch = 0.5 * (scans[i - 1]["imu"][1] + scans[i]["imu"][1])
        z_loc.append(z_loc[-1] - vx * dt * math.sin(pitch))
        g0, g1 = scans[i - 1]["gt"], scans[i]["gt"]
        cum_d.append(cum_d[-1] + math.hypot(g1[0] - g0[0], g1[1] - g0[1]))

    gt0z = scans[start_idx]["gt"][2]
    # Note: DEMBuilderCore adds spawn_elevation=7.2 internally, so pass elev relative to 7.2
    with out_bin.open("wb") as f:
        f.write(struct.pack("<IIfff", 0x5353444D, len(scans), stx, sty, stz))
        for i, s in enumerate(scans):
            g = s["gt"]
            if z_mode == "z0":
                elev = gt0z - 7.2
            elif z_mode == "zloc":
                elev = (z_loc[i] - z_loc[start_idx]) + (gt0z - 7.2)
            elif z_mode == "zgt":
                elev = g[2] - 7.2
            else:
                raise ValueError(z_mode)
            f.write(struct.pack("<8d", s["scan_stamp_s"], s["imu"][0], s["imu"][1], g[0], g[1], g[5], cum_d[i], elev))
            pts = clouds[f"c{i}"].astype(np.float32)
            f.write(struct.pack("<I", pts.shape[0]))
            if pts.shape[0] > 0:
                f.write(pts.tobytes())
    return scans


def read_grids_bin(path: Path) -> dict[int, tuple[float, float, np.ndarray]]:
    raw = path.read_bytes()
    off = 0
    out: dict[int, tuple[float, float, np.ndarray]] = {}
    while off < len(raw):
        idx, rows, cols = struct.unpack_from("<iii", raw, off)
        off += 12
        ox, oy = struct.unpack_from("<dd", raw, off)
        off += 16
        arr = np.frombuffer(raw, dtype=np.float32, count=rows * cols, offset=off).reshape((rows, cols)).copy()
        off += rows * cols * 4
        out[idx] = (ox, oy, arr)
    return out


def eval_grids_vs_gdem(grids: dict[int, tuple[float, float, np.ndarray]], gdem, gox, goy, gres):
    trims, fulls, biases, nccs, vcells = [], [], [], [], []
    for idx in sorted(grids):
        ox, oy, g = grids[idx]
        rows, cols = g.shape
        cc, rr = np.meshgrid(ox + np.arange(cols) + 0.5, oy + np.arange(rows) + 0.5)
        fm = np.isfinite(g)
        L = g[fm].astype(np.float64)
        G = sample_gdem(gdem, gox, goy, gres, cc[fm], rr[fm])
        ok = np.isfinite(G)
        L, G = L[ok], G[ok]
        if len(L) < 20:
            continue
        diff = G - L
        med = float(np.median(diff))
        ar = np.abs(diff - med)
        k80 = max(10, int(0.80 * len(ar)))
        trims.append(float(np.sqrt(np.mean(np.sort(ar)[:k80] ** 2))))
        fulls.append(float(np.sqrt(np.mean((diff - med) ** 2))))
        biases.append(float(np.mean(diff)))
        Lc, Gc = L - L.mean(), G - G.mean()
        nccs.append(float(((Lc @ Gc) / (np.linalg.norm(Lc) * np.linalg.norm(Gc) + 1e-12) + 1.0) / 2.0))
        vcells.append(len(L))
    if not trims:
        return {}
    return {
        "n_eval": len(trims),
        "trim80_mean_m": round(float(np.mean(trims)), 4),
        "trim80_max_m": round(float(np.max(trims)), 4),
        "full_rms_mean_m": round(float(np.mean(fulls)), 4),
        "bias_mean_m": round(float(np.mean(biases)), 4),
        "ncc_score_mean": round(float(np.mean(nccs)), 4),
        "valid_cells_mean": round(float(np.mean(vcells)), 1),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    gdem, gres, gox, goy = load_gdem(GDEM_PATH)

    # Single-factor ablation configs (exact production C++ DEMBuilderCore!)
    configs = [
        ("A_T21_baseline",      "z0",   -0.5, 1.5, 0, 50.0, 200, 0),
        ("B_zloc_only",         "zloc", -0.5, 1.5, 0, 50.0, 200, 0),
        ("C_post_gate_only",    "z0",   -0.5, 1.5, 1, 50.0, 200, 0),
        ("D_wide_gate_only",    "z0",   -3.0, 3.0, 0, 50.0, 200, 0),
        ("E_short_dist_only",   "z0",   -0.5, 1.5, 0, 10.0, 200, 0),
        ("F_T22_prod_200",      "zloc", -3.0, 3.0, 1, 10.0, 200, 0),
        ("F_T22_max20_cmp",     "zloc", -3.0, 3.0, 1, 10.0,  20, 0),
        ("G_post_h3_zloc_50",   "zloc", -3.0, 3.0, 1, 50.0, 200, 0),
        ("H_post_h3_gtz_10",    "zgt",  -3.0, 3.0, 1, 10.0, 200, 0),
        ("A_T21_post_tele",     "z0",   -0.5, 1.5, 0, 50.0, 200, 3),
        ("F_T22_post_tele",     "zloc", -3.0, 3.0, 1, 10.0, 200, 3),
        ("H_gtz_post_tele",     "zgt",  -3.0, 3.0, 1, 10.0, 200, 3),
    ]

    eq_rows = []
    ret_rows = []
    for ds in ("spawn", "ho_n2_slope"):
        meta_p = T22 / "raw_p1_scans" / f"{ds}_meta.json"
        npz_p = T22 / "raw_p1_scans" / f"{ds}_clouds.npz"
        bins = {}
        for zm in ("z0", "zloc", "zgt"):
            b0 = SCRATCH / f"{ds}_{zm}_s0.bin"
            export_ssdm(meta_p, npz_p, b0, zm, start_idx=0)
            bins[(zm, 0)] = b0
            if ds == "ho_n2_slope":
                b3 = SCRATCH / f"{ds}_{zm}_s3.bin"
                export_ssdm(meta_p, npz_p, b3, zm, start_idx=3)
                bins[(zm, 3)] = b3

        for label, zm, hmin, hmax, pg, rd, mc, s0 in configs:
            if ds == "spawn" and s0 != 0:
                continue
            ocsv = SCRATCH / f"{ds}_{label}.csv"
            ogrd = SCRATCH / f"{ds}_{label}.grids.bin"
            cmd = [
                str(DEM_CLI), "--in", str(bins[(zm, s0)]),
                "--out-csv", str(ocsv), "--out-grids", str(ogrd),
                "--hmin", str(hmin), "--hmax", str(hmax),
                "--post-gate", str(pg), "--roll-dist", str(rd),
                "--max-chunks", str(mc), "--spawn-elev", "7.2",
                "--track-prov", "1", "--build-every", "3", "--start-scan", str(s0),
            ]
            subprocess.run(cmd, check=True)
            grids = read_grids_bin(ogrd)
            ev = eval_grids_vs_gdem(grids, gdem, gox, goy, gres)
            with ocsv.open() as f:
                crows = list(csv.DictReader(f))
            mean_chunks = float(np.mean([int(r["chunks"]) for r in crows])) if crows else 0.0
            max_chunks_obs = max([int(r["chunks"]) for r in crows], default=0)
            hit_lim = sum(1 for r in crows if int(r["chunk_lim"]) == 1)
            mean_ret_d = float(np.mean([float(r["ret_dist_m"]) for r in crows])) if crows else 0.0
            max_ret_d = max([float(r["ret_dist_m"]) for r in crows], default=0.0)
            mean_age_s = float(np.mean([float(r["max_age_s"]) for r in crows])) if crows else 0.0
            mean_acc_ms = float(np.mean([float(r["acc_ms"]) for r in crows])) if crows else 0.0
            mean_bld_ms = float(np.mean([float(r["build_ms"]) for r in crows])) if crows else 0.0
            row = {
                "dataset": ds, "mode": label, "start_scan": s0, "z_mode": zm,
                "h_min": hmin, "h_max": hmax, "post_gate": bool(pg),
                "roll_dist_m": rd, "max_chunks_cfg": mc,
                **ev,
                "mean_chunks": round(mean_chunks, 1),
                "max_chunks_obs": max_chunks_obs,
                "chunk_lim_hits": hit_lim,
                "mean_ret_dist_m": round(mean_ret_d, 2),
                "max_ret_dist_m": round(max_ret_d, 2),
                "mean_max_age_s": round(mean_age_s, 2),
                "mean_acc_ms": round(mean_acc_ms, 3),
                "mean_build_ms": round(mean_bld_ms, 3),
            }
            eq_rows.append(row)
            ret_rows.append({
                "dataset": ds, "mode": label, "roll_dist_cfg_m": rd, "max_chunks_cfg": mc,
                "mean_chunks": row["mean_chunks"], "max_chunks_obs": max_chunks_obs,
                "chunk_lim_hits": hit_lim, "mean_ret_dist_m": row["mean_ret_dist_m"],
                "max_ret_dist_m": row["max_ret_dist_m"], "mean_max_age_s": row["mean_max_age_s"],
                "trim80_mean_m": row.get("trim80_mean_m"), "ncc_score_mean": row.get("ncc_score_mean"),
            })

    # Also check live Task 22 retention stats from local_dem_provenance.jsonl (check whether 200-chunk cap hits!)
    t22_runs = sorted([d for d in (T22 / "runs").iterdir() if d.is_dir() and not d.name.startswith("invalid_")])
    for d in t22_runs:
        pp = d / "local_dem_provenance.jsonl"
        if not pp.exists():
            continue
        recs = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        if not recs:
            continue
        ages = [float(r.get("max_age_s", 0.0)) for r in recs]
        uqs = [float(r.get("mean_uniq_scans", 0.0)) for r in recs]
        whf = [float(r.get("weighted_hist_frac", 0.0)) for r in recs]
        print(f"LIVE {d.name:26s}: n={len(recs):4d} mean_uniq={np.mean(uqs):5.1f} max_uniq_cell={np.max([r.get('max_uniq_scans',0) for r in recs]):5.1f} whf={np.mean(whf):.4f} max_age_s={np.max(ages):5.1f} (mean={np.mean(ages):4.1f})")

    with (OUT / "production_dem_equivalence.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eq_rows[0].keys()))
        w.writeheader()
        w.writerows(eq_rows)
    with (OUT / "submap_retention_analysis.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ret_rows[0].keys()))
        w.writeheader()
        w.writerows(ret_rows)

    print("\n=== PRODUCTION C++ DEM REPLAY (ho_n2_slope) ===")
    for r in eq_rows:
        if r["dataset"] == "ho_n2_slope":
            print(f"  {r['mode']:20s} trim80={r['trim80_mean_m']:.4f} full={r['full_rms_mean_m']:.4f} bias={r['bias_mean_m']:+.4f} "
                  f"ncc={r['ncc_score_mean']:.4f} cells={r['valid_cells_mean']:5.1f} chunks={r['mean_chunks']:5.1f}/{r['max_chunks_cfg']:3d} "
                  f"ret_d={r['mean_ret_dist_m']:4.2f}m age={r['mean_max_age_s']:5.2f}s bld={r['mean_build_ms']:5.2f}ms")


if __name__ == "__main__":
    main()
