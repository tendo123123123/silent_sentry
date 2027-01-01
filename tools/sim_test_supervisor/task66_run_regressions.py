#!/usr/bin/env python3
"""Task 66 P8 — Fresh XML-backed 10-suite regression runner (ROS_DOMAIN_ID=99).

Removes stale XMLs first, runs every suite freshly with zero duplicate counting,
computes SHA-256 digest of each JUnit/GTest XML, and writes `regression_test_results.json`.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
D66 = REPO / "docs/validation/task66_sensor_integrity_and_motion_controls"
XML_DIR = D66 / "runs/regression_xml"

GTEST_PKGS = [
    "ugv_estimation",
    "ugv_local_dem",
    "ugv_obstacle",
    "ugv_trn",
    "bot_navigation",
    "emcon_hardware_interface",
]

PYTEST_SUITES = [
    ("sim_test_supervisor", ["tools/sim_test_supervisor"]),
    ("sblp_planner", ["src/2_ugv_fleet_brain/sblp_planner/test"]),
    ("silent_sentry_eval", ["tools/silent_sentry_eval/tests"]),
    ("silent_sentry_recorder", ["tools/silent_sentry_recorder/tests"]),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_xml(path: Path) -> tuple[int, int, int, int]:
    root = ET.parse(path).getroot()
    if root.tag == "testsuites":
        suites = list(root.findall("testsuite"))
        if "tests" in root.attrib or not suites:
            tot = int(root.attrib.get("tests", 0))
            fail = int(root.attrib.get("failures", 0)) + int(root.attrib.get("errors", 0))
            skip = int(root.attrib.get("disabled", root.attrib.get("skipped", 0)))
        else:
            tot = sum(int(s.attrib.get("tests", 0)) for s in suites)
            fail = sum(int(s.attrib.get("failures", 0)) + int(s.attrib.get("errors", 0)) for s in suites)
            skip = sum(int(s.attrib.get("disabled", s.attrib.get("skipped", 0))) for s in suites)
    else:
        tot = int(root.attrib.get("tests", 0))
        fail = int(root.attrib.get("failures", 0)) + int(root.attrib.get("errors", 0))
        skip = int(root.attrib.get("disabled", root.attrib.get("skipped", 0)))
    return tot, tot - fail - skip, fail, skip


def main() -> int:
    if XML_DIR.exists():
        shutil.rmtree(XML_DIR)
    XML_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = "99"
    env["ROS_LOCALHOST_ONLY"] = "1"
    env.pop("CYCLONEDDS_URI", None)

    code_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()

    suites_out: list[dict] = []
    tot_all = pass_all = fail_all = skip_all = 0

    # 1. C++ GTest suites via existing build/ test binaries (clean XMLs first)
    for pkg in GTEST_PKGS:
        tdir = REPO / "build" / pkg / "test_results" / pkg
        if tdir.exists():
            shutil.rmtree(tdir)
        rc = subprocess.run(
            ["colcon", "test", "--packages-select", pkg, "--event-handlers", "console_direct-"],
            cwd=REPO, env=env, capture_output=True, text=True,
        ).returncode
        xmls = sorted(tdir.glob("*.gtest.xml")) if tdir.exists() else []
        st = sp = sf = ss = 0
        digests = []
        for xp in xmls:
            dst = XML_DIR / f"{pkg}__{xp.name}"
            shutil.copy2(xp, dst)
            t, p, f, sk = _parse_xml(dst)
            st += t; sp += p; sf += f; ss += sk
            digests.append({"file": dst.name, "sha256": _sha256(dst)})
        suites_out.append({
            "suite": pkg, "kind": "gtest", "total": st, "passed": sp,
            "failed": sf, "skipped": ss, "xml_count": len(xmls),
            "xml_digests": digests, "rc": rc,
        })
        tot_all += st; pass_all += sp; fail_all += sf; skip_all += ss
        print(f"[gtest] {pkg:26s} {sp}/{st} (fail={sf}, skip={ss}, rc={rc})", flush=True)

    # 2. Python pytest suites (explicit JUnit XML per suite, zero stale XMLs)
    for name, paths in PYTEST_SUITES:
        xp = XML_DIR / f"{name}.junit.xml"
        cmd = [
            sys.executable, "-m", "pytest", "-q",
            f"--junitxml={xp}",
            *paths,
        ]
        # Avoid pytest-launch-testing plugin issues by passing -p no:launch_testing only if needed
        p_env = env.copy()
        extra_py: list[str] = []
        if name == "silent_sentry_eval":
            extra_py.append(str(REPO / "tools/silent_sentry_eval"))
        elif name == "silent_sentry_recorder":
            extra_py.extend([str(REPO / "tools/silent_sentry_recorder"), str(REPO / "tools/silent_sentry_eval")])
        elif name == "sblp_planner":
            extra_py.append(str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
        if extra_py:
            cur_py = p_env.get("PYTHONPATH", "")
            p_env["PYTHONPATH"] = ":".join(extra_py + ([cur_py] if cur_py else []))
        try:
            proc_res = subprocess.run(cmd, cwd=REPO, env=p_env, capture_output=True, text=True, timeout=600)
            rc = proc_res.returncode
            if rc != 0:
                print(f"  [{name} stderr tail]: {proc_res.stdout[-400:]}\n{proc_res.stderr[-400:]}", flush=True)
        except subprocess.TimeoutExpired as exc:
            rc = 124
            print(f"  [{name} TIMEOUT]: {str(exc.stdout or '')[-400:]}\n{str(exc.stderr or '')[-400:]}", flush=True)
        t, p, f, sk = _parse_xml(xp) if xp.exists() else (0, 0, 1, 0)
        digests = [{"file": xp.name, "sha256": _sha256(xp)}] if xp.exists() else []
        suites_out.append({
            "suite": name, "kind": "pytest", "total": t, "passed": p,
            "failed": f, "skipped": sk, "xml_count": 1 if xp.exists() else 0,
            "xml_digests": digests, "rc": rc,
        })
        tot_all += t; pass_all += p; fail_all += f; skip_all += sk
        print(f"[pytest] {name:25s} {p}/{t} (fail={f}, skip={sk}, rc={rc})", flush=True)

    # Identify new Task 66 tests count explicitly inside sim_test_supervisor
    t66_xml = XML_DIR / "sim_test_supervisor.junit.xml"
    t66_new_cnt = 0
    if t66_xml.exists():
        root = ET.parse(t66_xml).getroot()
        t66_new_cnt = sum(1 for tc in root.iter("testcase") if "test_task66_integrity" in tc.attrib.get("classname", ""))

    out = {
        "schema_version": "task66_regression_v1",
        "code_commit": code_commit,
        "ros_domain_id": 99,
        "xml_backed": True,
        "task65_baseline_passed": 839,
        "task66_new_tests": t66_new_cnt,
        "note": "Fresh XML-backed runs across all 10 suites with zero stale XMLs and zero duplicate counting.",
        "suites": suites_out,
        "total_tests": tot_all,
        "total_passed": pass_all,
        "total_failed": fail_all,
        "total_skipped": skip_all,
    }
    (D66 / "regression_test_results.json").write_text(json.dumps(out, indent=2))
    print(f"TOTAL: {pass_all}/{tot_all} passed (fail={fail_all}, skip={skip_all}, new_t66={t66_new_cnt})")
    return 0 if fail_all == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
