#!/usr/bin/env python3
"""Task 59: XML-backed 10-suite regression matrix under ROS_DOMAIN_ID=99."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task59_actuation_integrity_and_mobility"
RUNS = OUT / "runs"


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
    xml_dir = RUNS / "regression_xml_t59"
    xml_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = "99"
    base_pp = env.get("PYTHONPATH", "")
    results = []
    tot_all = pass_all = fail_all = skip_all = 0

    for name in ("ugv_estimation", "ugv_local_dem", "ugv_obstacle", "ugv_trn", "bot_navigation", "emcon_hardware_interface"):
        bdir = REPO / "build" / name
        p = subprocess.run(["ctest", "--test-dir", str(bdir), "--output-on-failure", "-E", "flake8|pep257|uncrustify|cpplint|lint_cmake|xmllint|copyright"], env=env, capture_output=True, text=True)
        xmls = sorted(bdir.rglob("*.gtest.xml"))
        t = f = s = 0
        for xp in xmls:
            a, b, c = _parse_junit(xp)
            t += a
            f += b
            s += c
        if not xmls:
            f = 0 if p.returncode == 0 else 1
        pas = t - f - s
        tot_all += t
        pass_all += pas
        fail_all += f
        skip_all += s
        results.append({"suite": name, "kind": "gtest", "total": t, "passed": pas, "failed": f, "skipped": s})
        print(f"{name}: {pas}/{t} (failed={f}, skipped={s})", flush=True)

    py_suites = [
        ("sim_test_supervisor", REPO / "tools/sim_test_supervisor", ""),
        ("sblp_planner", REPO / "src/2_ugv_fleet_brain/sblp_planner/test", ""),
        ("silent_sentry_eval", REPO / "tools/silent_sentry_eval/tests", f"{REPO / 'tools/silent_sentry_eval'}:{REPO / 'tools/silent_sentry_eval/src'}"),
        ("silent_sentry_recorder", REPO / "tools/silent_sentry_recorder/tests", f"{REPO / 'tools/silent_sentry_recorder'}:{REPO / 'tools/silent_sentry_recorder/src'}"),
    ]
    for name, tgt, extra_pp in py_suites:
        xp = xml_dir / f"{name}.xml"
        sub_env = dict(env)
        if extra_pp:
            sub_env["PYTHONPATH"] = f"{extra_pp}:{base_pp}" if base_pp else extra_pp
        p = subprocess.run([sys.executable, "-m", "pytest", str(tgt), f"--junitxml={xp}", "-q"], env=sub_env, capture_output=True, text=True, cwd=REPO)
        t, f, s = _parse_junit(xp) if xp.exists() else (0, 1, 0)
        pas = t - f - s
        tot_all += t
        pass_all += pas
        fail_all += f
        skip_all += s
        results.append({"suite": name, "kind": "pytest", "total": t, "passed": pas, "failed": f, "skipped": s})
        print(f"{name}: {pas}/{t} (failed={f}, skipped={s})", flush=True)
        if f > 0:
            print(p.stdout[-1200:], flush=True)

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    out = {"schema_version": 1, "code_commit": commit, "ros_domain_id": 99, "xml_backed": True, "suites": results, "total": tot_all, "passed": pass_all, "failed": fail_all, "skipped": skip_all}
    (OUT / "regression_test_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"TOTAL: {pass_all}/{tot_all} passed (failed={fail_all}, skipped={skip_all})", flush=True)
    return 0 if fail_all == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
