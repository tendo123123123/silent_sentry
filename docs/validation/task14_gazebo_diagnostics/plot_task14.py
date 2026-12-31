#!/usr/bin/env python3
"""Generate Task 14 validation plots from compact CSV/JSON diagnostic outputs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def load_csv(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def fval(row: Dict, key: str) -> float:
    v = row.get(key, "")
    return float(v) if v not in ("", None, "None") else float("nan")


def bval(row: Dict, key: str) -> float:
    v = str(row.get(key, "")).strip().lower()
    if v == "true":
        return 1.0
    if v == "false":
        return 0.0
    return float("nan")


def gt_speeds(rows: List[Dict]) -> List[float]:
    out = [0.0]
    for a, b in zip(rows, rows[1:]):
        dt = fval(b, "sim_rel_s") - fval(a, "sim_rel_s")
        if dt > 1e-6:
            out.append(math.hypot(fval(b, "gt_x") - fval(a, "gt_x"), fval(b, "gt_y") - fval(a, "gt_y")) / dt)
        else:
            out.append(float("nan"))
    return out


def main() -> None:
    d = Path(__file__).resolve().parent

    # 1. wheel_rotation_vs_physical_motion.png
    rows_s = load_csv(d / "stall_diag_trajectory.csv")
    sum_s = json.loads((d / "stall_diag_summary.json").read_text()) if (d / "stall_diag_summary.json").exists() else {}
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    if rows_s:
        t = [fval(r, "sim_rel_s") for r in rows_s]
        cmd_v = [fval(r, "cmd_v") for r in rows_s]
        gv = gt_speeds(rows_s)
        rw = [0.5 * (abs(fval(r, "bl_vel")) + abs(fval(r, "br_vel"))) * 0.175 for r in rows_s]
        fw = [0.5 * (abs(fval(r, "fl_vel")) + abs(fval(r, "fr_vel"))) * 0.175 for r in rows_s]
        slip = [fval(r, "slip_ratio") for r in rows_s]
        stall = [bval(r, "stall_active") for r in rows_s]
        zupt = [bval(r, "zupt_active") for r in rows_s]

        axes[0].plot(t, cmd_v, "k--", lw=1.5, label="Commanded v (m/s)")
        axes[0].plot(t, gv, "g-", lw=1.8, label="Physical GT speed (m/s, eval only)")
        axes[0].plot(t, rw, "r-", lw=1.2, alpha=0.85, label="Rear drive wheels ω·r (m/s)")
        axes[0].plot(t, fw, "b:", lw=1.4, label="Front passive wheels ω·r (m/s)")
        axes[0].set_ylabel("Speed (m/s)")
        axes[0].set_ylim(-0.08, 0.56)
        axes[0].set_title(f"Stall Diagnostic Run — Exit={sum_s.get('termination_reason')}, wheel_stop={sum_s.get('wheel_stop', {}).get('status')}")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="lower left", fontsize=8, ncol=2, framealpha=0.92)

        axes[1].plot(t, slip, "purple", lw=1.5, label="/terramechanic/slip_ratio")
        axes[1].axhline(0.7, color="orange", ls="--", lw=1.0, label="stall_slip_ratio_thresh (0.7)")
        axes[1].set_ylabel("Slip ratio")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper left", fontsize=8, framealpha=0.92)

        axes[2].step(t, stall, where="post", color="red", lw=1.8, label="/terramechanic/stall_active")
        axes[2].step(t, zupt, where="post", color="teal", lw=1.3, ls="--", label="/terramechanic/zupt_active")
        axes[2].set_ylabel("Flag (0/1)")
        axes[2].set_xlabel("Relative simulation time (s)")
        axes[2].set_ylim(-0.15, 1.25)
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="center right", fontsize=8, framealpha=0.92)

        for ax in axes:
            if sum_s.get("physical_stall_onset_sim_rel_s") is not None:
                ax.axvline(sum_s["physical_stall_onset_sim_rel_s"], color="magenta", ls=":", lw=1.4)
            if sum_s.get("window_start_sim_rel_s") is not None:
                ax.axvline(sum_s["window_start_sim_rel_s"], color="orange", ls="--", lw=1.3)
            if sum_s.get("detection_sim_rel_s") is not None:
                ax.axvline(sum_s["detection_sim_rel_s"], color="red", ls="-", lw=1.5)
    fig.suptitle("Task 14 — Wheel Rotation vs. Physical Motion & Existing Terramechanic Diagnostics", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(d / "wheel_rotation_vs_physical_motion.png", dpi=140)
    plt.close(fig)

    # 2. watchdog_timing.png (zoomed around stall onset, window start, detection)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    if rows_s:
        t = [fval(r, "sim_rel_s") for r in rows_s]
        gv = gt_speeds(rows_s)
        rw = [0.5 * (abs(fval(r, "bl_vel")) + abs(fval(r, "br_vel"))) * 0.175 for r in rows_s]
        t_det = sum_s.get("detection_sim_rel_s") or t[-1]
        t_min = max(0.0, t_det - 8.0)
        mask = [ti >= t_min for ti in t]
        tm = [ti for ti, m in zip(t, mask) if m]
        gm = [vi for vi, m in zip(gv, mask) if m]
        rm = [vi for vi, m in zip(rw, mask) if m]
        ax.plot(tm, gm, "g-o", ms=3.5, lw=1.8, label="Physical GT speed (m/s)")
        ax.plot(tm, rm, "r-s", ms=3.0, lw=1.3, label="Rear drive wheels ω·r (m/s)")
        if sum_s.get("physical_stall_onset_sim_rel_s") is not None:
            ax.axvline(sum_s["physical_stall_onset_sim_rel_s"], color="magenta", ls=":", lw=2.0,
                       label=f"Physical stall onset ({sum_s['physical_stall_onset_sim_rel_s']:.2f} s)")
        if sum_s.get("window_start_sim_rel_s") is not None:
            ax.axvline(sum_s["window_start_sim_rel_s"], color="orange", ls="--", lw=1.8,
                       label=f"Watchdog window start ({sum_s['window_start_sim_rel_s']:.2f} s)")
        if sum_s.get("detection_sim_rel_s") is not None:
            ax.axvline(sum_s["detection_sim_rel_s"], color="red", ls="-", lw=2.0,
                       label=f"Detection / zero-cmd ({sum_s['detection_sim_rel_s']:.2f} s)")
        ws = sum_s.get("wheel_stop") or {}
        cl = sum_s.get("cleanup") or {}
        ax.text(0.02, 0.04,
                f"window_latency={sum_s.get('window_latency_s')} s  |  "
                f"physical_latency={sum_s.get('physical_stall_latency_s')} s\n"
                f"zero_cmd: {cl.get('zero_cmd_successes')}/{cl.get('zero_cmd_attempts')} ok, "
                f"{cl.get('zero_cmd_failures')} fail  |  "
                f"wheel_stop={ws.get('status')} (fresh={ws.get('fresh_samples')})",
                transform=ax.transAxes, fontsize=8.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.92))
        ax.set_ylim(-0.12, 0.56)
        ax.set_xlabel("Relative simulation time (s)")
        ax.set_ylabel("Speed (m/s)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="center left", fontsize=8.5, framealpha=0.92)
    fig.suptitle("Task 14 — Watchdog v2 Timing Decomposition (Physical Onset vs. Window Start vs. Detection)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(d / "watchdog_timing.png", dpi=140)
    plt.close(fig)

    # 3. steering_convention.png
    rows_st = load_csv(d / "steering_trajectory.csv")
    sum_st = json.loads((d / "steering_summary.json").read_text()) if (d / "steering_summary.json").exists() else {}
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    if rows_st:
        t = [fval(r, "sim_rel_s") for r in rows_st]
        cmd_w = [fval(r, "cmd_w") for r in rows_st]
        fl_s = [fval(r, "fl_steer_deg") for r in rows_st]
        fr_s = [fval(r, "fr_steer_deg") for r in rows_st]
        om_k = [fval(r, "omega_kinem") for r in rows_st]
        im_g = [fval(r, "imu_gz") for r in rows_st]
        gyaw = [fval(r, "gt_yaw_deg") for r in rows_st]
        oyaw = [fval(r, "odom_yaw_deg") for r in rows_st]

        axes[0].plot(t, cmd_w, "k-", lw=1.6, label="Commanded /cmd_vel angular.z (rad/s)")
        axes[0].plot(t, om_k, "b--", lw=1.4, label="/terramechanic/omega_kinem (rad/s)")
        axes[0].plot(t, im_g, "r:", lw=1.5, label="/imu angular_velocity.z (rad/s)")
        axes[0].axhline(0, color="gray", lw=0.6)
        axes[0].set_ylabel("Yaw rate (rad/s)")
        axes[0].set_title(f"Unobstructed Low-Speed Steering Convention Test [exit={sum_st.get('termination_reason')}]")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="upper right", fontsize=8, framealpha=0.92)

        axes[1].plot(t, fl_s, "c-", lw=1.6, label="FL steering joint pos (deg)")
        axes[1].plot(t, fr_s, "m--", lw=1.4, label="FR steering joint pos (deg)")
        axes[1].axhline(0, color="gray", lw=0.6)
        axes[1].set_ylabel("Joint angle (deg)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper right", fontsize=8, framealpha=0.92)

        # Shift GT yaw to start at 0 deg for direct comparison with odom yaw
        gy0 = gyaw[0] if gyaw else 0.0
        axes[2].plot(t, [y - gy0 for y in gyaw], "g-", lw=1.8, label="GT Δyaw (deg, eval only)")
        if any(math.isfinite(y) for y in oyaw):
            oy0 = next(y for y in oyaw if math.isfinite(y))
            axes[2].plot(t, [y - oy0 for y in oyaw], "b--", lw=1.4, label="Terramechanic odom Δyaw (deg)")
        axes[2].axhline(0, color="gray", lw=0.6)
        axes[2].set_ylabel("Relative yaw (deg)")
        axes[2].set_xlabel("Relative simulation time (s)")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="lower left", fontsize=8, framealpha=0.92)
    fig.suptitle("Task 14 — End-to-End Ackermann Steering & Yaw Polarity Verification", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(d / "steering_convention.png", dpi=140)
    plt.close(fig)

    # 4. collision_geometry.png (measured Gazebo contact points & normals)
    cpath = d / "collision_diagnostics.json"
    if cpath.exists():
        cd = json.loads(cpath.read_text())
        contacts = cd.get("contacts_by_link", {})
        fig, (ax_xz, ax_xy) = plt.subplots(1, 2, figsize=(11.5, 4.8))
        colors = {"base_footprint": "red", "base_front_left_wheel": "blue",
                  "base_front_right_wheel": "green", "base_back_right_wheel": "orange",
                  "base_back_left_wheel": "purple"}
        # Draw robot base box around final pose (15.6061, 0.9516, 8.2302)
        cx, cy, cz = 15.6061, 0.9516, 8.2302
        # Side view (X-Z)
        rect_xz = patches.Rectangle((cx - 0.685, cz - 0.0325), 1.37, 0.415,
                                    linewidth=1.6, edgecolor="navy", facecolor="lightblue", alpha=0.35, label="base_collision box")
        ax_xz.add_patch(rect_xz)
        # Top view (X-Y)
        rect_xy = patches.Rectangle((cx - 0.685, cy - 0.185), 1.37, 0.37,
                                    linewidth=1.6, edgecolor="navy", facecolor="lightblue", alpha=0.35, label="base_collision box")
        ax_xy.add_patch(rect_xy)

        for link, evs in contacts.items():
            if not evs or "position" not in evs[0] or evs[0]["position"] is None:
                continue
            p = evs[0]["position"]
            n = evs[0]["normal"]
            col = colors.get(link, "black")
            ax_xz.scatter([p["x"]], [p["z"]], c=col, s=65, zorder=5, label=f"{link}")
            ax_xz.arrow(p["x"], p["z"], n["x"] * 0.25, n["z"] * 0.25,
                        head_width=0.035, color=col, length_includes_head=True)
            ax_xy.scatter([p["x"]], [p["y"]], c=col, s=65, zorder=5, label=f"{link}")
            ax_xy.arrow(p["x"], p["y"], n["x"] * 0.25, n["y"] * 0.25,
                        head_width=0.035, color=col, length_includes_head=True)

        ax_xz.set_title("Side View (X–Z): Measured Gazebo Contacts & Normals")
        ax_xz.set_xlabel("World X (m)")
        ax_xz.set_ylabel("World Z (m)")
        ax_xz.set_aspect("equal", adjustable="datalim")
        ax_xz.grid(True, alpha=0.3)
        ax_xz.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

        ax_xy.set_title("Top View (X–Y): Measured Gazebo Contacts & Normals")
        ax_xy.set_xlabel("World X (m)")
        ax_xy.set_ylabel("World Y (m)")
        ax_xy.set_aspect("equal", adjustable="datalim")
        ax_xy.grid(True, alpha=0.3)
        ax_xy.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

        fig.suptitle("Task 14 — Live Gazebo Contact Geometry at x ≈ 15.606 m (Front Bumper Normal = [-0.998, +0.036, -0.054])",
                     fontsize=11.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(d / "collision_geometry.png", dpi=140)
        plt.close(fig)

    print("Generated Task 14 plots.")


if __name__ == "__main__":
    main()
