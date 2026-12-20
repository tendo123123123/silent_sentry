#!/usr/bin/env python3
"""Generate Task 13 validation plots from compact experiment CSV/JSON outputs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_csv(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def fval(row: Dict, key: str) -> float:
    v = row.get(key, "")
    return float(v) if v not in ("", None, "None") else float("nan")


def compute_gt_speed(rows: List[Dict]) -> List[float]:
    speeds = [0.0]
    for a, b in zip(rows, rows[1:]):
        dt = fval(b, "sim_rel_s") - fval(a, "sim_rel_s")
        if dt > 1e-6:
            d = math.hypot(fval(b, "gt_x") - fval(a, "gt_x"), fval(b, "gt_y") - fval(a, "gt_y"))
            speeds.append(d / dt)
        else:
            speeds.append(float("nan"))
    return speeds


def compute_disp_from_start(rows: List[Dict]) -> List[float]:
    if not rows:
        return []
    x0, y0 = fval(rows[0], "gt_x"), fval(rows[0], "gt_y")
    return [math.hypot(fval(r, "gt_x") - x0, fval(r, "gt_y") - y0) for r in rows]


def main() -> None:
    out = Path(__file__).resolve().parent
    modes = ["B_stationary", "A_unobstructed", "C_task12_repro"]
    data = {m: load_csv(out / f"{m}_trajectory.csv") for m in modes}
    summaries = {}
    for m in modes:
        p = out / f"{m}_summary.json"
        if p.exists():
            summaries[m] = json.loads(p.read_text())

    # 1. command_vs_physical_motion.png (3-panel comparison across A, B, C)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=False)
    titles = {
        "B_stationary": "Exp B — Intentional Stationary (Zero Command, Watchdog Must Not Trip)",
        "A_unobstructed": "Exp A — Unobstructed Straight Motion (Watchdog Monitors Liveness)",
        "C_task12_repro": "Exp C — Task 12 Immobilization Reproduction (Supervised Termination)",
    }
    for ax, m in zip(axes, modes):
        rows = data[m]
        if not rows:
            ax.set_title(titles[m] + " [NO DATA]")
            continue
        t = [fval(r, "sim_rel_s") for r in rows]
        cmd_v = [fval(r, "cmd_v") for r in rows]
        gt_v = compute_gt_speed(rows)
        # Rear wheel linear equivalent speed (radius = 0.175 m)
        wh_v = [
            0.5 * (abs(fval(r, "back_left_vel")) + abs(fval(r, "back_right_vel"))) * 0.175
            if (math.isfinite(fval(r, "back_left_vel")) and math.isfinite(fval(r, "back_right_vel")))
            else float("nan")
            for r in rows
        ]
        # Front passive wheel linear equivalent speed (radius = 0.175 m)
        fw_v = [
            0.5 * (abs(fval(r, "front_left_vel")) + abs(fval(r, "front_right_vel"))) * 0.175
            if (math.isfinite(fval(r, "front_left_vel")) and math.isfinite(fval(r, "front_right_vel")))
            else float("nan")
            for r in rows
        ]

        ax.plot(t, cmd_v, "k--", lw=1.6, label="Commanded linear speed (m/s)")
        ax.plot(t, gt_v, "g-", lw=1.8, label="Physical GT speed (m/s, eval only)")
        ax.plot(t, wh_v, "r-", lw=1.2, alpha=0.8, label="Rear drive wheels ω·r (m/s)")
        if any(math.isfinite(v) for v in fw_v):
            ax.plot(t, fw_v, "b:", lw=1.4, label="Front passive wheels ω·r (m/s)")

        s = summaries.get(m, {})
        reason = s.get("termination_reason", "?")
        if s.get("stall_onset_sim_rel_s") is not None:
            ax.axvline(s["stall_onset_sim_rel_s"], color="orange", ls="--", lw=1.3, label=f"Watchdog window start ({s['stall_onset_sim_rel_s']:.2f}s)")
        if s.get("detection_sim_rel_s") is not None and reason == "immobilized":
            ax.axvline(s["detection_sim_rel_s"], color="red", ls="-", lw=1.6, label=f"Watchdog stop ({s['detection_sim_rel_s']:.2f}s)")

        ax.set_title(f"{titles[m]}  [exit={reason}]", fontsize=10.5)
        ax.set_ylabel("Speed (m/s)")
        ax.set_xlabel("Relative simulation time (s)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", fontsize=8, ncol=2, framealpha=0.92)
        if m != "B_stationary":
            ax.set_ylim(-0.08, 0.56)

    fig.suptitle("Task 13 — Commanded Speed vs. Wheel Speed vs. Physical Ground-Truth Speed", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "command_vs_physical_motion.png", dpi=140)
    plt.close(fig)

    # 2. immobilization_timeline.png (Exp C detail: GT x/y, yaw/steer, wheel speeds, watchdog stop)
    rows_c = data["C_task12_repro"]
    sum_c = summaries.get("C_task12_repro", {})
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    if rows_c:
        t = [fval(r, "sim_rel_s") for r in rows_c]
        gt_x = [fval(r, "gt_x") for r in rows_c]
        gt_y = [fval(r, "gt_y") for r in rows_c]
        gt_yaw = [fval(r, "gt_yaw_deg") for r in rows_c]
        fl_st = [math.degrees(fval(r, "front_left_steer_rad")) for r in rows_c]
        cmd_v = [fval(r, "cmd_v") for r in rows_c]
        bl_v = [fval(r, "back_left_vel") for r in rows_c]
        br_v = [fval(r, "back_right_vel") for r in rows_c]
        fl_v = [fval(r, "front_left_vel") for r in rows_c]
        fr_v = [fval(r, "front_right_vel") for r in rows_c]

        axes[0].plot(t, gt_x, "b-", lw=1.8, label="GT X (m, world frame)")
        ax0r = axes[0].twinx()
        ax0r.plot(t, gt_y, "g-", lw=1.5, label="GT Y (m, world frame)")
        axes[0].set_ylabel("GT X (m)", color="b")
        ax0r.set_ylabel("GT Y (m)", color="g")
        axes[0].set_title(f"Exp C — Immobilization Timeline [reason={sum_c.get('termination_reason')}, latency={sum_c.get('termination_latency_s')}s]", fontsize=11)
        axes[0].grid(True, alpha=0.3)
        l1, lb1 = axes[0].get_legend_handles_labels()
        l2, lb2 = ax0r.get_legend_handles_labels()
        axes[0].legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)

        axes[1].plot(t, gt_yaw, "m-", lw=1.6, label="GT Yaw (deg, world frame)")
        ax1r = axes[1].twinx()
        ax1r.plot(t, fl_st, "c--", lw=1.4, label="FL steering angle (deg)")
        axes[1].set_ylabel("GT Yaw (deg)", color="m")
        ax1r.set_ylabel("Steering angle (deg)", color="c")
        axes[1].grid(True, alpha=0.3)
        l1, lb1 = axes[1].get_legend_handles_labels()
        l2, lb2 = ax1r.get_legend_handles_labels()
        axes[1].legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8, framealpha=0.92)

        axes[2].plot(t, [v / 0.175 for v in cmd_v], "k--", lw=1.4, label="Cmd equiv. ω = cmd_v / 0.175 (rad/s)")
        axes[2].plot(t, bl_v, "r-", lw=1.2, alpha=0.85, label="Rear-left wheel ω (rad/s)")
        axes[2].plot(t, br_v, "orange", lw=1.2, alpha=0.85, label="Rear-right wheel ω (rad/s)")
        axes[2].plot(t, fl_v, "b:", lw=1.3, label="Front-left wheel ω (rad/s)")
        axes[2].plot(t, fr_v, "g:", lw=1.3, label="Front-right wheel ω (rad/s)")
        axes[2].set_ylabel("Wheel angular velocity (rad/s)")
        axes[2].set_xlabel("Relative simulation time (s)")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="lower left", fontsize=8, ncol=2, framealpha=0.92)
        axes[2].set_ylim(-0.85, 3.05)

        for ax in axes:
            if sum_c.get("stall_onset_sim_rel_s") is not None:
                ax.axvline(sum_c["stall_onset_sim_rel_s"], color="orange", ls="--", lw=1.2)
            if sum_c.get("detection_sim_rel_s") is not None and sum_c.get("termination_reason") == "immobilized":
                ax.axvline(sum_c["detection_sim_rel_s"], color="red", ls="-", lw=1.5)
    else:
        axes[0].set_title("Exp C — NO DATA")

    fig.suptitle("Task 13 — Detailed Immobilization Timeline (Gazebo Ground Truth, Steering, & Wheel Joints)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "immobilization_timeline.png", dpi=140)
    plt.close(fig)
    print("Generated command_vs_physical_motion.png and immobilization_timeline.png")


if __name__ == "__main__":
    main()
