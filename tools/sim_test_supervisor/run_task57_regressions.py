#!/usr/bin/env python3
"""Task 57: XML-backed 10-suite regression matrix under ROS_DOMAIN_ID=99."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task57_terrain_traversability_and_patrol"
RUNS = OUT / "runs"

SUITES = [
    ("ugv_estimation", "gtest", "build/ugv_estimation"),
    ("ugv_local_dem", "gtest", "build/ugv_local_dem"),
    ("ugv_obstacle", "gtest", "build/ugv_obstacle"),
    ("ugv_trn", "gtest", "build/ugv_trn"),
    ("bot_navigation", "gtest", "build/bot_navigation"),
    ("emcon_hardware_interface", "gtest", "build/emcon_hardware_interface"),
    ("sim_test_supervisor", "pytest", "tools/sim_test_supervisor"),
    ("sblp_planner", "pytest", "src/2_ugv_fleet_brain/sblp_planner/test"),
    ("silent_sentry_eval", "pytest", "tools/silent_sentry_eval/tests"),
    ("silent_sentry_recorder", "pytest", "tools/silent_sentry_recorder/tests"),
]


def _parse_junit(xml_path: Path) -> tuple[int, int, int]:
    root = ET.parse(xml_path).getroot()
    total = failed = skipped = 0
    for tc in root.iter("testcase"):
        total += 1
        if tc.find("failure") is not None or tc.find("error") is not None:
            failed += 1
        elif tc.find("skipped") is not None:
            skipped += 1
    return total, failed, skipped


def main() -> int:
    xml_dir = RUNS / "regression_xml_t57"
    xml_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = "99"
    results = []
    tot_all = pass_all = fail_all = skip_all = 0
    for name, kind, rel in SUITES:
        if kind == "gtest":
            bdir = REPO / rel
            p = subprocess.run(["ctest", "--test-dir", str(bdir), "--output-on-failure", "-E", "flake8|pep257|uncrustify|cpplint|lint_cmake|xmllint|copyright"], env=env, capture_output=True, text=True)
            # Parse unique testcases from all gtest XMLs inside build dir
            xmls = sorted(bdir.rglob("*.gtest.xml"))
            if xmls:
                t = f = s = 0
                for xp in xmls:
                    a, b, c = _parse_junit(xp)
                    t += a; f += b; s += c
            else:
                t = 0; f = 0 if p.returncode == 0 else 1; s = 0
        else:
            xp = xml_dir / f"{name}.xml"
            cmd = [sys.executable, "-m", "pytest", str(REPO / rel), f"--junitxml={xp}", "-q"]
            sub_env = dict(env)
            if name == "silent_sentry_eval":
                sub_env["PYTHONPATH"] = f"{REPO / 'tools/silent_sentry_eval/src'}:{REPO / 'tools/silent_sentry_eval'}:{sub_env.get('PYTHONPATH', '')}"
            elif name == "silent_sentry_recorder":
                sub_env["PYTHONPATH"] = f"{REPO / 'tools/silent_sentry_recorder/src'}:{REPO / 'tools/silent_sentry_recorder'}:{sub_env.get('PYTHONPATH', '')}"
            p = subprocess.run(cmd, env=sub_env, capture_output=True, text=True, cwd=REPO)
            if xp.exists():
                t, f, s = _parse_junit(xp)
            else:
                t = 0; f = 1; s = 0
        passed = t - f - s
        tot_all += t; pass_all += passed; fail_all += f; skip_all += s
        results.append({"suite": name, "kind": kind, "total": t, "passed": passed, "failed": f, "skipped": s})
        print(f"{name}: {passed}/{t} (failed={f}, skipped={s})", flush=True)
        if f > 0 and p.returncode != 0:
            print(p.stdout[-1200:], flush=True)
            print(p.stderr[-800:], flush=True)

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    out = {
        "schema_version": 1, "code_commit": commit, "ros_domain_id": 99, "xml_backed": True,
        "suites": results,
        "total": tot_all, "passed": pass_all, "failed": fail_all, "skipped": skip_all,
    }
    (OUT / "regression_test_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"TOTAL: {pass_all}/{tot_all} passed (failed={fail_all}, skipped={skip_all})", flush=True)
    return 0 if fail_all == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
