#!/usr/bin/env python3
"""Task 67 P4 — Integrated 6-session whole-map development campaign runner.

Reuses the validated `task60_runner` / `task51_fleet_runner` production stack
(frozen `baseline` A0, `task24`, `enable_trn_factors=true`, `zero_delta_debounce_s=0.10`,
three fixed whole-map regions, independent production SBLP) wrapped with
`experiment_lifecycle.py` preflight and post-session cleanliness gates.

Session order: J1_r1, J2_r1, J3_r1, J3_r2, J2_r2, J1_r2 (600 s each, 3 robots).
Strictly forbids J4 and J5.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import rclpy

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task67_integrated_system_evaluation"
RUNS = OUT / "runs/p4_integrated"
WORLD = "thar_desert"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))

import experiment_lifecycle as el  # noqa: E402
import task60_runner as t60  # noqa: E402
import task51_fleet_runner as t51  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_runner_utils import cleanup_owned_group  # noqa: E402
from task46_fleet_runner import _ensure_cyclone_cfg, _start_clock_bridge  # noqa: E402

PLAN = [
    ("J1", "J1_r1"),
    ("J2", "J2_r1"),
    ("J3", "J3_r1"),
    ("J3", "J3_r2"),
    ("J2", "J2_r2"),
    ("J1", "J1_r2"),
]
BOTS = ("alpha", "beta", "gamma")


def _append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if hdr:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-pgid", type=int, default=1764601)
    ap.add_argument("--duration-s", type=float, default=600.0)
    ap.add_argument("--only", default="", help="Optional comma-separated tags, e.g. J1_r1,J2_r1")
    args = ap.parse_args()

    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    if Path("/tmp/ss_cyclone_fleet3.xml").exists():
        os.environ["CYCLONEDDS_URI"] = "file:///tmp/ss_cyclone_fleet3.xml"
    env = os.environ.copy()

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    selected = [p for p in PLAN if not only or p[1] in only]
    for grp, _ in selected:
        if grp in t60.FORBIDDEN_KEYS:
            raise SystemExit(f"REFUSED: {grp} is strictly reserved!")

    freeze = json.loads((OUT / "configuration_freeze.json").read_text())
    t60._apply_whole_map()
    t60._set_variant(freeze["selected_navigation_variant"])
    _ensure_cyclone_cfg()
    dem = load_dem_bin(t60.DEM_BIN)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    camp_dir = RUNS / f"T67_campaign_{ts}"
    camp_dir.mkdir(parents=True, exist_ok=True)
    (camp_dir / "configuration_freeze_ref.json").write_text(json.dumps({
        "freeze_git_commit": freeze["git_commit"],
        "variant": freeze["selected_navigation_variant"],
        "duration_s": args.duration_s,
        "selected": selected,
    }, indent=2))

    # Write campaign_id marker so downstream aggregators find the exact run directory
    (OUT / "runs/latest_p4_campaign.txt").write_text(str(camp_dir.relative_to(REPO)) + "\n")

    manifest: dict[str, Any] = {
        "campaign_dir": str(camp_dir.relative_to(REPO)),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "variant": freeze["selected_navigation_variant"],
        "target_sim_s": args.duration_s,
        "sessions": [],
    }

    rclpy.init()
    clk = None
    try:
        clk = _start_clock_bridge(camp_dir)
        clk_pgid = os.getpgid(clk.pid)
        time.sleep(1.5)

        for grp, tag in selected:
            seeds = {b: t60.ALLOWED_SEEDS[grp][b] for b in BOTS}
            print(f"\n=== [T67 P4] Starting {tag} (group={grp}, seeds={seeds}, dur={args.duration_s}s) ===", flush=True)

            # Preflight cleanliness gate (allowing persistent world + our single clock bridge)
            pre = el.preflight_environment_check(env, bots=BOTS, world=WORLD, allow_world_pgid=args.world_pgid)
            pre_non_clk = [p for p in pre["residual_procs"] if p["pgid"] != clk_pgid]
            pre_ok = (len(pre_non_clk) == 0) and all(
                v for k, v in pre["verdicts"].items() if k != "ZERO_RESIDUAL_OWNED_PROCESSES"
            )
            if not pre_ok:
                print(f"  [BLOCKED] {tag} preflight dirty: non_clk={len(pre_non_clk)} failed={pre['failed_checks']}", flush=True)
                manifest["sessions"].append({"session": tag, "group": grp, "status": "BLOCKED_PREFLIGHT", "failed": pre["failed_checks"]})
                break

            t_s0 = time.monotonic()
            s_out: dict[str, Any] = {"session": tag, "group": grp, "status": "FAILED"}
            err_msg = ""
            try:
                t51.run_async_session(
                    camp_dir, tag, list(BOTS), seeds, dem,
                    target_sim_s=args.duration_s, curved_reverse=True, short_escape_arcs=False,
                )
                s_out = t60._enrich_t60(camp_dir / tag, target_sim_s=args.duration_s, variant=freeze["selected_navigation_variant"], grp=grp, mode="fleet")
                s_out["status"] = "COMPLETED"
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                print(f"  [ERROR] {tag}: {err_msg}", flush=True)
                s_out["error"] = err_msg
            finally:
                # Strict post-session entity removal + native sensor silence + world health gate
                t_cl0 = time.monotonic()
                rms = [el.verify_robot_removal(b, world=WORLD) for b in BOTS]
                post = el.preflight_environment_check(env, bots=BOTS, world=WORLD, allow_world_pgid=args.world_pgid)
                post_non_clk = [p for p in post["residual_procs"] if p["pgid"] != clk_pgid]
                post_ok = (len(post_non_clk) == 0) and all(
                    v for k, v in post["verdicts"].items() if k != "ZERO_RESIDUAL_OWNED_PROCESSES"
                )
                cl_dur = round(time.monotonic() - t_cl0, 2)
                for rm in rms:
                    _append_csv(OUT / "simulator_entity_lifecycle.csv", {
                        "session": tag, "robot": rm["bot"],
                        "service_true": rm["service_true"],
                        "entity_state_post": rm["entity_state"],
                        "imu_status_post": rm["imu_status"],
                        "lidar_status_post": rm["lidar_status"],
                        "navsat_pubs_post": rm["navsat_pubs"],
                        "absent_and_silent": rm["absent_and_silent"],
                    })
                _append_csv(OUT / "inter_trial_cleanliness.csv", {
                    "trial_id": tag, "bots": "|".join(BOTS),
                    "preflight_clean": pre_ok, "post_clean": post_ok,
                    "epoch_sim_ns": "", "drained_cb": "", "rejected_stale": "",
                    "cleanup_s": cl_dur, "residual_pids": len(post_non_clk),
                    "entities_absent": all(r["entity_state"] == "ABSENT" for r in rms),
                    "native_imu_silent": all(r["imu_status"] in ("ABSENT_AND_SILENT", "ADVERTISED_BUT_SILENT") for r in rms),
                    "verdict": "CLEAN" if post_ok else f"DIRTY:{','.join(post['failed_checks'])}",
                })
                el.archive_hygiene_snapshot(camp_dir / f"{tag}_hygiene.json", {"pre": pre, "removals": rms, "post": post})
                s_out["wall_elapsed_s"] = round(time.monotonic() - t_s0, 1)
                s_out["post_clean"] = post_ok
                manifest["sessions"].append(s_out)
                (OUT / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                print(f"=== [T67 P4] Finished {tag}: status={s_out['status']} post_clean={post_ok} wall={s_out['wall_elapsed_s']}s ===", flush=True)
    finally:
        if clk is not None:
            cleanup_owned_group(clk.pid, clk)
        rclpy.shutdown()

    (camp_dir / "campaign_summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"=== TASK 67 P4 CAMPAIGN COMPLETE: {len(manifest['sessions'])}/{len(selected)} sessions ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
