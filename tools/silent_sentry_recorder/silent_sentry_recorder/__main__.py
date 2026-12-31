"""CLI entrypoint for silent_sentry_recorder."""

from __future__ import annotations

import argparse
import pathlib

from .export import export_topic_to_eval_json
from .recorder import TopicSpec, record_topics


def _parse_topic(raw: str) -> TopicSpec:
    if ":" not in raw:
        raise argparse.ArgumentTypeError(f"Expected TOPIC:MSG_TYPE, got {raw!r}")
    topic, msg_type = raw.split(":", 1)
    return TopicSpec(topic=topic, msg_type=msg_type)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="silent-sentry-recorder",
        description="Generic standalone ROS 2 scientific data recorder.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record", help="Record selected ROS 2 topics to JSONL + manifest.")
    rec.add_argument("--topic", action="append", required=True, type=_parse_topic, help="TOPIC:MSG_TYPE")
    rec.add_argument("--output-dir", required=True)
    rec.add_argument("--run-tag", default="recording")
    rec.add_argument("--exact-dir", default=None)
    rec.add_argument("--use-sim-time", action="store_true")
    rec.add_argument("--duration-s", type=float, default=None)
    rec.add_argument("--idle-timeout-s", type=float, default=None)
    rec.add_argument("--qos-reliability", choices=("reliable", "best_effort"), default="reliable")

    exp = sub.add_parser("export", help="Export one recorded topic to silent_sentry_eval JSON.")
    exp.add_argument("--recording-dir", required=True)
    exp.add_argument("--topic", required=True)
    exp.add_argument("--output", required=True)
    exp.add_argument("--name", default=None)
    exp.add_argument("--frame-id", default=None)
    exp.add_argument("--child-frame-id", default=None)

    args = parser.parse_args()
    if args.cmd == "record":
        out = record_topics(
            topics=args.topic,
            output_dir=args.output_dir,
            run_tag=args.run_tag,
            exact_dir=args.exact_dir,
            use_sim_time=args.use_sim_time,
            duration_s=args.duration_s,
            idle_timeout_s=args.idle_timeout_s,
            qos_reliability=args.qos_reliability,
        )
        print(out)
    else:
        out = export_topic_to_eval_json(
            recording_dir=args.recording_dir,
            topic=args.topic,
            output_path=pathlib.Path(args.output),
            stream_name=args.name,
            frame_id=args.frame_id,
            child_frame_id=args.child_frame_id,
        )
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
