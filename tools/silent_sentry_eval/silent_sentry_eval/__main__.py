"""CLI entrypoint for offline evaluation, inventory, and metric reconciliation."""

from __future__ import annotations

import argparse
import pathlib

from .inventory import build_inventory
from .io import load_stream_json, make_unique_output_dir, write_report
from .metrics import align_and_evaluate
from .reconcile import reconcile_historical
from .schema import EvalWindow


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="silent_sentry_eval",
        description="Offline evaluation, evidence inventory, and historical metric reconciliation.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    inv = sub.add_parser("inventory", help="Generate read-only SHA-256 evidence inventory.")
    inv.add_argument("--validation-dir", required=True)
    inv.add_argument("--output-dir", required=True)
    inv.add_argument("--run-tag", default="evidence_inventory")

    rec = sub.add_parser("reconcile", help="Reconcile metrics across legacy validation CSVs.")
    rec.add_argument("--validation-dir", required=True)
    rec.add_argument("--output-dir", required=True)
    rec.add_argument("--run-tag", default="reconciliation")

    ev = sub.add_parser("eval", help="Evaluate two explicit JSON trajectory streams.")
    ev.add_argument("--reference", required=True)
    ev.add_argument("--estimate", required=True)
    ev.add_argument("--output-dir", required=True)
    ev.add_argument("--run-tag", default="eval")
    ev.add_argument("--time-field", choices=("source_time_s", "receive_time_s"), default="source_time_s")
    ev.add_argument("--alignment-mode", choices=("nearest", "linear_interpolate"), default="linear_interpolate")
    ev.add_argument("--max-time-diff-s", type=float, default=0.25)
    ev.add_argument("--duplicate-policy", choices=("error", "keep_first", "keep_last"), default="error")
    ev.add_argument("--window-clock", choices=("sim", "wall"), default=None)
    ev.add_argument("--window-start", type=float, default=None)
    ev.add_argument("--window-end", type=float, default=None)

    args = parser.parse_args()
    out_dir = make_unique_output_dir(pathlib.Path(args.output_dir), args.run_tag)

    if args.cmd == "inventory":
        payload = build_inventory(args.validation_dir)
        out_path = write_report(payload, out_dir / "evidence_inventory.json")
    elif args.cmd == "reconcile":
        payload = reconcile_historical(args.validation_dir)
        out_path = write_report(payload, out_dir / "historical_reconciliation.json")
    else:
        ref = load_stream_json(args.reference)
        est = load_stream_json(args.estimate)
        win = None
        if args.window_clock is not None or args.window_start is not None or args.window_end is not None:
            win = EvalWindow(
                clock_domain=args.window_clock or ref.clock_domain,
                start_s=args.window_start,
                end_s=args.window_end,
            )
        report = align_and_evaluate(
            ref,
            est,
            window=win,
            time_field=args.time_field,
            alignment_mode=args.alignment_mode,
            max_time_diff_s=args.max_time_diff_s,
            duplicate_policy=args.duplicate_policy,
        )
        out_path = write_report(report, out_dir / "eval_report.json")

    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
