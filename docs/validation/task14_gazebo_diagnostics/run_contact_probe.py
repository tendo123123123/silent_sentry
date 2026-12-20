#!/usr/bin/env python3
"""Temporary simulation-only contact probe for Task 14.

Generates a temporary SDF copy of bot.urdf.xacro (leaving repo files untouched)
with <sensor type="contact"> attached to chassis, wheel, and steering links,
spawns it as `alpha_diag` just behind the Task 12/13 barrier at (14.2, 0.90, 8.8),
drives straight via gz-transport wheel cmd_vel for a bounded interval, captures
actual Gazebo contact events, and removes `alpha_diag` immediately afterward.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List


CONTACT_LINKS = [
    ("base_footprint", "base_footprint_fixed_joint_lump__base_collision_collision"),
    ("base_front_left_wheel", "base_front_left_wheel_collision_collision"),
    ("base_front_right_wheel", "base_front_right_wheel_collision_collision"),
    ("base_back_left_wheel", "base_back_left_wheel_collision_collision"),
    ("base_back_right_wheel", "base_back_right_wheel_collision_collision"),
    ("base_front_left_steering", "base_front_left_steering_collision_collision"),
    ("base_front_right_steering", "base_front_right_steering_collision_collision"),
]


def build_diag_sdf(out_sdf: Path, bot_name: str = "alpha_diag") -> List[str]:
    urdf_xml = subprocess.check_output(
        ["xacro", "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro", f"bot_name:={bot_name}"],
        text=True,
    )
    tmp_urdf = Path("/tmp/alpha_diag.urdf")
    tmp_urdf.write_text(urdf_xml)
    sdf_xml = subprocess.check_output(["gz", "sdf", "-p", str(tmp_urdf)], text=True)

    root = ET.fromstring(sdf_xml)
    model = root.find("model")
    if model is None:
        raise RuntimeError("No <model> in converted SDF")
    model.attrib["name"] = bot_name

    # Disable LiDAR/camera/navsat sensors on diag model to stay lightweight.
    for link in model.findall("link"):
        for s in list(link.findall("sensor")):
            if s.attrib.get("type") in ("gpu_lidar", "navsat", "imu"):
                link.remove(s)

    topics = []
    for link_name, col_name in CONTACT_LINKS:
        link = next((l for l in model.findall("link") if l.attrib.get("name") == link_name), None)
        if link is None:
            continue
        col = next((c for c in link.findall("collision") if c.attrib.get("name") == col_name), None)
        if col is None:
            continue
        topic = f"/diag/{bot_name}/contact/{link_name}"
        sensor = ET.SubElement(link, "sensor", {"name": f"contact_{link_name}", "type": "contact"})
        ET.SubElement(sensor, "always_on").text = "true"
        ET.SubElement(sensor, "update_rate").text = "20"
        # Also record the counterfactual note from the task14 chassis-raised-0.5m check
        # Remove <topic> override so Gazebo Harmonic uses its default contact sensor topic.
        contact_el = ET.SubElement(sensor, "contact")
        ET.SubElement(contact_el, "collision").text = col_name
        topics.append(topic)

    out_sdf.write_text(ET.tostring(root, encoding="unicode"))
    return topics


def parse_contacts_text(raw: str, max_events: int = 8) -> List[Dict]:
    events = []
    blocks = raw.split("contact {")
    for blk in blocks[1:]:
        c1 = re.search(r'collision1\s*\{[^}]*name:\s*"([^"]+)"', blk)
        c2 = re.search(r'collision2\s*\{[^}]*name:\s*"([^"]+)"', blk)
        pos = re.search(r"position\s*\{([^}]*)\}", blk)
        nrm = re.search(r"normal\s*\{([^}]*)\}", blk)
        dep = re.search(r"depth:\s*([-\deE.+]+)", blk)

        def _vec(m):
            if not m:
                return None
            txt = m.group(1)
            out = {}
            for ax in ("x", "y", "z"):
                am = re.search(rf"{ax}:\s*([-\deE.+]+)", txt)
                out[ax] = round(float(am.group(1)), 4) if am else 0.0
            return out

        if c1 and c2:
            events.append({
                "collision1": c1.group(1),
                "collision2": c2.group(1),
                "position": _vec(pos),
                "normal": _vec(nrm),
                "depth": round(float(dep.group(1)), 5) if dep else None,
            })
        if len(events) >= max_events:
            break
    return events


def main() -> None:
    out_dir = Path("docs/validation/task14_gazebo_diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    bot_name = "alpha_diag"
    sdf_path = Path("/tmp/alpha_diag_contact.sdf")
    topics = build_diag_sdf(sdf_path, bot_name)
    print(f"Built {sdf_path} with {len(topics)} contact sensors: {topics}")

    def remove_diag():
        subprocess.run(
            [
                "gz", "service", "-s", "/world/thar_desert/remove",
                "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
                "--timeout", "3000", "--req", f'name: "{bot_name}" type: MODEL',
            ],
            capture_output=True, text=True,
        )

    remove_diag()
    time.sleep(0.5)

    report: Dict = {
        "diagnostic_model": bot_name,
        "spawn_pose": {"x": 14.2, "y": 0.90, "z": 8.6, "yaw_rad": 0.0},
        "contact_topics_configured": topics,
        "contact_topics_live": [],
        "pose_samples": [],
        "contacts_by_link": {},
    }

    try:
        sp = subprocess.run(
            [
                "ros2", "run", "ros_gz_sim", "create",
                "-world", "thar_desert",
                "-file", str(sdf_path),
                "-name", bot_name,
                "-x", "14.2", "-y", "0.90", "-z", "8.6",
            ],
            capture_output=True, text=True, timeout=20,
        )
        report["spawn_rc"] = sp.returncode
        report["spawn_stdout_tail"] = (sp.stdout or "").strip().splitlines()[-3:]
        print(f"Spawn rc={sp.returncode}: {report['spawn_stdout_tail']}")
        time.sleep(2.5)

        live_raw = subprocess.check_output(["gz", "topic", "-l"], text=True, timeout=5)
        live_topics = [
            t.strip() for t in live_raw.splitlines()
            if f"/model/{bot_name}/" in t and "/contact" in t
        ]
        report["contact_topics_live"] = live_topics
        print(f"Live contact topics: {live_topics}")

        # Drive straight forward with rear wheels at 2.571 rad/s (~0.45 m/s) for 5.5s
        def pub_vel(w_rad_s: float):
            for j in ("base_back_left_wheel_joint", "base_back_right_wheel_joint"):
                subprocess.run(
                    [
                        "gz", "topic", "-t", f"/model/{bot_name}/joint/{j}/cmd_vel",
                        "-m", "gz.msgs.Double", "-p", f"data: {w_rad_s}",
                    ],
                    capture_output=True, timeout=2,
                )

        # Zero steering
        for j in ("base_front_left_steering_joint", "base_front_right_steering_joint"):
            subprocess.run(
                [
                    "gz", "topic", "-t", f"/model/{bot_name}/joint/{j}/cmd_pos",
                    "-m", "gz.msgs.Double", "-p", "data: 0.0",
                ],
                capture_output=True, timeout=2,
            )

        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.5:
            pub_vel(2.571)
            time.sleep(0.5)
            try:
                p = subprocess.check_output(
                    ["timeout", "1.5", "gz", "topic", "-e", "-t", f"/model/{bot_name}/pose", "-n", "1"],
                    text=True, stderr=subprocess.DEVNULL,
                )
                pm = re.search(r"position\s*\{([^}]*)\}", p)
                if pm:
                    pt = {ax: round(float(re.search(rf"{ax}:\s*([-\deE.+]+)", pm.group(1)).group(1)), 4) for ax in ("x", "y", "z")}
                    report["pose_samples"].append({"el_s": round(time.monotonic() - t0, 2), **pt})
                    print(f"  el={time.monotonic()-t0:.2f}s pos={pt}")
            except Exception:
                pass

        # Capture contact snapshots while pressing lightly against barrier (before zeroing!)
        for topic in live_topics:
            link_key = topic.split("/link/")[1].split("/")[0] if "/link/" in topic else topic.split("/")[-1]
            try:
                raw = subprocess.check_output(
                    ["timeout", "1.5", "gz", "topic", "-e", "-t", topic, "-n", "1"],
                    text=True, stderr=subprocess.DEVNULL,
                )
                evs = parse_contacts_text(raw, max_events=8)
                report["contacts_by_link"][link_key] = evs
                if evs:
                    print(f"  CONTACT [{link_key}]: {len(evs)} events; first={evs[0]}")
            except Exception as exc:
                report["contacts_by_link"][link_key] = [{"error": "no_contact_within_1.5s"}]

        # Zero wheels cleanly
        for _ in range(3):
            pub_vel(0.0)
            time.sleep(0.1)
    finally:
        remove_diag()
        rem = subprocess.run(
            ["gz", "topic", "-l"], capture_output=True, text=True, timeout=5
        )
        still_present = any(bot_name in l for l in (rem.stdout or "").splitlines())
        report["removed_verified"] = not still_present
        print(f"Removed alpha_diag verified={report['removed_verified']}")

    out_path = out_dir / "collision_diagnostics.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
