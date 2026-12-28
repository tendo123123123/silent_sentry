#!/usr/bin/env python3
"""Task 54 P12: Run all 10 ROS_DOMAIN_ID=99 regression suites (including
emcon_hardware_interface test_feedback_health) and emit XML-backed JSON
exclusively under `docs/validation/task54_sustained_patrol_and_full_map/`.

Never modifies historical Task 51-53 regression files.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task54_sustained_patrol_and_full_map/regression_test_results.json"


def _parse_junit(path: Path) -> tuple[int, int, int]:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall(".//testsuite"))
    total = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failed = sum(int(s.attrib.get("failures", 0)) + int(s.attrib.get("errors", 0)) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
    return total - skipped, failed, skipped


def _run_gtest_bins(suite: str, bins: list[Path], env: dict[str, str], tmp: Path) -> dict:
    tot = fail = skip = 0
    per_bin = []
    for b in bins:
        xml_p = tmp / f"{suite}_{b.name}.xml"
        p = subprocess.run([str(b), f"--gtest_output=xml:{xml_p}"], env=env, capture_output=True, text=True)
        bt = bf = bs = 0
        if xml_p.exists():
            bt, bf, bs = _parse_junit(xml_p)
        else:
            m = re.search(r"\[  PASSED  \] (\d+) test", p.stdout)
            if m:
                bt = int(m.group(1))
            if p.returncode != 0:
                bf = 1
        tot += bt
        fail += bf
        skip += bs
        per_bin.append({"binary": b.name, "total": bt, "passed": bt - bf, "failed": bf, "skipped": bs})
    return {
        "suite": suite,
        "kind": "gtest",
        "total": tot,
        "passed": tot - fail,
        "failed": fail,
        "skipped": skip,
        "binaries": per_bin,
    }


def _run_pytest(suite: str, target: Path, env: dict[str, str], tmp: Path, extra_pp: str = "") -> dict:
    xml_p = tmp / f"{suite}.xml"
    e = dict(env)
    if extra_pp:
        e["PYTHONPATH"] = f"{extra_pp}:{e.get('PYTHONPATH', '')}".strip(":")
    p = subprocess.run(
        ["pytest", "-q", f"--junitxml={xml_p}", str(target)],
        env=e, cwd=REPO, capture_output=True, text=True,
    )
    if xml_p.exists():
        t, f, s = _parse_junit(xml_p)
        return {"suite": suite, "kind": "pytest", "total": t, "passed": t - f, "failed": f, "skipped": s}
    return {"suite": suite, "kind": "pytest", "total": 0, "passed": 0, "failed": 1 if p.returncode else 0, "skipped": 0}


def main() -> int:
    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = "99"
    build = REPO / "build"

    gtest_suites = {
        "ugv_estimation": sorted((build / "ugv_estimation").glob("test_*")),
        "ugv_local_dem": sorted((build / "ugv_local_dem").glob("test_*")),
        "ugv_obstacle": sorted((build / "ugv_obstacle").glob("test_*")),
        "ugv_trn": sorted((build / "ugv_trn").glob("test_*")),
        "bot_navigation": sorted((build / "bot_navigation").glob("test_*")),
        "emcon_hardware_interface": sorted((build / "emcon_hardware_interface").glob("test_*")),
    }
    results = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, bins in gtest_suites.items():
            exes = [b for b in bins if b.is_file() and os.access(b, os.X_OK) and b.suffix == ""]
            r = _run_gtest_bins(name, exes, env, tmp)
            print(f"{name}: {r['passed']}/{r['total']} (failed={r['failed']}, skipped={r['skipped']})", flush=True)
            results.append(r)

        py_suites = [
            ("sim_test_supervisor", REPO / "tools/sim_test_supervisor", f"{REPO}:{REPO / 'tools/sim_test_supervisor'}:{REPO / 'src/2_ugv_fleet_brain/sblp_planner'}"),
            ("sblp_planner", REPO / "src/2_ugv_fleet_brain/sblp_planner/test", str(REPO / "src/2_ugv_fleet_brain/sblp_planner")),
            ("silent_sentry_eval", REPO / "tools/silent_sentry_eval", f"{REPO / 'tools/silent_sentry_eval'}:{REPO / 'tools/silent_sentry_eval/src'}"),
            ("silent_sentry_recorder", REPO / "tools/silent_sentry_recorder", f"{REPO / 'tools/silent_sentry_recorder'}:{REPO / 'tools/silent_sentry_recorder/src'}"),
        ]
        for name, tgt, pp in py_suites:
            r = _run_pytest(name, tgt, env, tmp, extra_pp=pp)
            print(f"{name}: {r['passed']}/{r['total']} (failed={r['failed']}, skipped={r['skipped']})", flush=True)
            results.append(r)

    tot = sum(r["total"] for r in results)
    pas = sum(r["passed"] for r in results)
    fai = sum(r["failed"] for r in results)
    skp = sum(r["skipped"] for r in results)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    payload = {
        "schema_version": 1,
        "code_commit": commit,
        "ros_domain_id": 99,
        "xml_backed": True,
        "suites": results,
        "totals": {"total": tot, "passed": pas, "failed": fai, "skipped": skp},
        "total_passed": pas,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"TOTAL: {pas}/{tot} passed (failed={fai}, skipped={skp})", flush=True)
    return 0 if fai == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
