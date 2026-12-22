#!/usr/bin/env python3
"""Task 27 P3: Live Gazebo Harmonic contact-sensor positive & negative controls.

Uses the already-loaded `gz::sim::systems::Contact` plugin in `thar_desert.sdf:26`.
Creates temporary SDF models ONLY in a clear elevated/offset test patch (x=-40, y=-40),
subscribes via `gz topic -e -t <topic>`, and ALWAYS removes all temporary models in finally:
  1. Positive control: static sensor plate + dynamic cube dropped directly onto it.
  2. Negative control: static sensor plate with clear 2 m air gap (no drop).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def contact_plate_sdf(name: str, x: float, y: float, z: float, topic: str) -> str:
    return (
        f'<sdf version="1.8"><model name="{name}"><static>true</static>'
        f'<pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>'
        f'<link name="link">'
        f'<collision name="col"><geometry><box><size>2.0 2.0 0.2</size></box></geometry></collision>'
        f'<visual name="vis"><geometry><box><size>2.0 2.0 0.2</size></box></geometry></visual>'
        f'<sensor name="contact_sensor" type="contact">'
        f'<always_on>true</always_on><update_rate>50</update_rate>'
        f'<contact><collision>col</collision></contact>'
        f'<topic>{topic}</topic>'
        f'</sensor></link></model></sdf>'
    )


def dynamic_cube_sdf(name: str, x: float, y: float, z: float) -> str:
    return (
        f'<sdf version="1.8"><model name="{name}"><static>false</static>'
        f'<pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>'
        f'<link name="link">'
        f'<inertial><mass>1.0</mass><inertia><ixx>0.02</ixx><iyy>0.02</iyy><izz>0.02</izz></inertia></inertial>'
        f'<collision name="col"><geometry><box><size>0.4 0.4 0.4</size></box></geometry></collision>'
        f'<visual name="vis"><geometry><box><size>0.4 0.4 0.4</size></box></geometry></visual>'
        f'</link></model></sdf>'
    )


def spawn_sdf(sdf: str) -> bool:
    req = f'sdf: "{sdf.replace(chr(34), chr(92) + chr(34))}"'
    res = subprocess.run(
        ["gz", "service", "-s", "/world/thar_desert/create",
         "--reqtype", "gz.msgs.EntityFactory", "--reptype", "gz.msgs.Boolean",
         "--timeout", "4000", "--req", req],
        capture_output=True, text=True, check=False,
    )
    return "data: true" in res.stdout


def remove_model(name: str):
    subprocess.run(
        ["gz", "service", "-s", "/world/thar_desert/remove",
         "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
         "--timeout", "3000", "--req", f'name: "{name}" type: MODEL'],
        capture_output=True, text=True, check=False,
    )


def probe_topic_messages(topic: str, listen_s: float = 3.0) -> tuple[bool, int, str]:
    try:
        res = subprocess.run(
            ["timeout", str(listen_s), "gz", "topic", "-e", "-t", topic, "-n", "3"],
            capture_output=True, text=True, check=False,
        )
        out = res.stdout.strip()
        n_contacts = out.count("contact {")
        return (n_contacts > 0), n_contacts, out[:500]
    except Exception as exc:
        return False, 0, str(exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    pos_plate = "t27_pos_plate"
    pos_cube = "t27_pos_cube"
    neg_plate = "t27_neg_plate"
    # Gazebo Harmonic auto-publishes contact sensors on /world/<w>/model/<m>/link/<l>/sensor/<s>/contact
    pos_topic = f"/world/thar_desert/model/{pos_plate}/link/link/sensor/contact_sensor/contact"
    neg_topic = f"/world/thar_desert/model/{neg_plate}/link/link/sensor/contact_sensor/contact"

    try:
        for m in (pos_plate, pos_cube, neg_plate):
            remove_model(m)
        time.sleep(0.5)

        # Positive control: sensor plate at z=25.0 (high clear air) + cube dropped from z=25.8
        ok_pp = spawn_sdf(contact_plate_sdf(pos_plate, -40.0, -40.0, 25.0, pos_topic))
        ok_pc = spawn_sdf(dynamic_cube_sdf(pos_cube, -40.0, -40.0, 25.8))
        time.sleep(0.6)
        # Check topic list
        topics = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True).stdout
        pos_listed = pos_topic in topics
        pos_hit, pos_n, pos_sample = probe_topic_messages(pos_topic, listen_s=4.0)

        # Negative control: sensor plate alone at z=28.0 (clear air, nothing touching it)
        ok_np = spawn_sdf(contact_plate_sdf(neg_plate, -45.0, -45.0, 28.0, neg_topic))
        time.sleep(0.6)
        topics2 = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True).stdout
        neg_listed = neg_topic in topics2
        neg_hit, neg_n, neg_sample = probe_topic_messages(neg_topic, listen_s=3.0)

        report = {
            "positive_control": {
                "plate_spawned": ok_pp,
                "cube_spawned": ok_pc,
                "topic_advertised": pos_listed,
                "contact_events_detected": pos_hit,
                "contact_count_in_3_msgs": pos_n,
                "sample_excerpt": pos_sample,
            },
            "negative_control": {
                "plate_spawned": ok_np,
                "topic_advertised": neg_listed,
                "contact_events_detected": neg_hit,
                "contact_count_in_3_msgs": neg_n,
                "sample_excerpt": neg_sample,
            },
            "pipeline_validated": bool(pos_listed and pos_hit and (not neg_hit)),
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        for m in (pos_plate, pos_cube, neg_plate):
            remove_model(m)


if __name__ == "__main__":
    main()
