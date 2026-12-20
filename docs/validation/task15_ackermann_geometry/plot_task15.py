#!/usr/bin/env python3
"""Generate Task 15 before/after Ackermann validation plots."""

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
    with open(path) as f:
        return list(csv.DictReader(f))


def fval(r: Dict, k: str) -> float:
    v = r.get(k, "")
    return float(v) if v not in ("", None, "None") else float("nan")


def main() -> None:
    d = Path(__file__).resolve().parent
    base = load_csv(d / "baseline_raw.csv")
    corr = load_csv(d / "corrected_raw.csv")

    tb = [fval(r, "sim_rel_s") for r in base]
    tc = [fval(r, "sim_rel_s") for r in corr]

    # 1. steering_angles_before_after.png
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)
    ax0.plot(tb, [fval(r, "cmd_steer_j0_deg") for r in base], "b--", lw=1.3, label="Cmd j0 (y<0, RIGHT)")
    ax0.plot(tb, [fval(r, "meas_steer_j0_deg") for r in base], "b-", lw=1.5, label="Meas j0 (y<0, RIGHT)")
    ax0.plot(tb, [fval(r, "cmd_steer_j1_deg") for r in base], "r--", lw=1.3, label="Cmd j1 (y>0, LEFT)")
    ax0.plot(tb, [fval(r, "meas_steer_j1_deg") for r in base], "r-", lw=1.5, label="Meas j1 (y>0, LEFT)")
    ax0.axhline(14.989, color="k", ls=":", lw=1.2, label="URDF limit (±14.99°)")
    ax0.axhline(-14.989, color="k", ls=":", lw=1.2)
    ax0.set_title("Baseline — Inner Wheel Commands ±16.56° (Clipped by Gazebo at ±14.99°)")
    ax0.set_ylabel("Steering angle (deg)")
    ax0.set_ylim(-18.5, 18.5)
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower left", fontsize=7.8, ncol=3, framealpha=0.92)

    ax1.plot(tc, [fval(r, "cmd_steer_j0_deg") for r in corr], "b--", lw=1.3, label="Cmd j0 (y<0, RIGHT)")
    ax1.plot(tc, [fval(r, "meas_steer_j0_deg") for r in corr], "b-", lw=1.5, label="Meas j0 (y<0, RIGHT)")
    ax1.plot(tc, [fval(r, "cmd_steer_j1_deg") for r in corr], "r--", lw=1.3, label="Cmd j1 (y>0, LEFT)")
    ax1.plot(tc, [fval(r, "meas_steer_j1_deg") for r in corr], "r-", lw=1.5, label="Meas j1 (y>0, LEFT)")
    ax1.axhline(14.989, color="k", ls=":", lw=1.2, label="URDF limit (±14.99°)")
    ax1.axhline(-14.989, color="k", ls=":", lw=1.2)
    ax1.set_title("Corrected — Front Track 0.68 m, Inner Wheel Exactly ±14.99° (Zero Clipping)")
    ax1.set_ylabel("Steering angle (deg)")
    ax1.set_xlabel("Relative simulation time (s)")
    ax1.set_ylim(-18.5, 18.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=7.8, ncol=3, framealpha=0.92)

    fig.suptitle("Task 15 — Commanded vs. Measured Steering Angles (Before vs. After)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(d / "steering_angles_before_after.png", dpi=140)
    plt.close(fig)

    # 2. wheel_velocities_before_after.png
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 7.0), sharex=True)
    ax0.plot(tb, [fval(r, "cmd_wheel_j0_rads") for r in base], "b--", lw=1.3, label="Cmd wh j0 (y<0, RIGHT)")
    ax0.plot(tb, [fval(r, "meas_wheel_j0_rads") for r in base], "b-", lw=1.4, label="Meas wh j0 (y<0, RIGHT)")
    ax0.plot(tb, [fval(r, "cmd_wheel_j1_rads") for r in base], "r--", lw=1.3, label="Cmd wh j1 (y>0, LEFT)")
    ax0.plot(tb, [fval(r, "meas_wheel_j1_rads") for r in base], "r-", lw=1.4, label="Meas wh j1 (y>0, LEFT)")
    ax0.set_title("Baseline — Rear Drive Wheel Differential")
    ax0.set_ylabel("Wheel ω (rad/s)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower left", fontsize=8, ncol=2, framealpha=0.92)

    ax1.plot(tc, [fval(r, "cmd_wheel_j0_rads") for r in corr], "b--", lw=1.3, label="Cmd wh j0 (y<0, RIGHT)")
    ax1.plot(tc, [fval(r, "meas_wheel_j0_rads") for r in corr], "b-", lw=1.4, label="Meas wh j0 (y<0, RIGHT)")
    ax1.plot(tc, [fval(r, "cmd_wheel_j1_rads") for r in corr], "r--", lw=1.3, label="Cmd wh j1 (y>0, LEFT)")
    ax1.plot(tc, [fval(r, "meas_wheel_j1_rads") for r in corr], "r-", lw=1.4, label="Meas wh j1 (y>0, LEFT)")
    ax1.set_title("Corrected — Rear Drive Wheel Differential (Clamped to ±10 rad/s, Exact ICR)")
    ax1.set_ylabel("Wheel ω (rad/s)")
    ax1.set_xlabel("Relative simulation time (s)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8, ncol=2, framealpha=0.92)

    fig.suptitle("Task 15 — Rear Wheel Differential Velocities (Before vs. After)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(d / "wheel_velocities_before_after.png", dpi=140)
    plt.close(fig)

    # 3. steering_limits.png (analytical envelope vs commanded steering angle)
    L, Tf, d_lim = 0.90, 0.68, 0.2616
    T_old = 0.67
    d_c_max = math.atan(1.0 / (1.0 / math.tan(d_lim) + (Tf / 2.0) / L))
    req_wz = [i * 0.005 for i in range(-60, 61)]  # at v=0.25 m/s
    base_inner, corr_inner, corr_outer = [], [], []
    for wz in req_wz:
        d_raw = math.atan(L * (-wz) / 0.25)
        dc_old = max(-d_lim, min(d_lim, d_raw))
        if abs(dc_old) < 1e-4:
            bi = 0.0
        else:
            r_old = L / math.tan(abs(dc_old))
            bi = math.degrees(math.atan(L / (r_old - T_old / 2.0))) * (1 if dc_old > 0 else -1)
        dc_new = max(-d_c_max, min(d_c_max, d_raw))
        if abs(dc_new) < 1e-4:
            ci, co = 0.0, 0.0
        else:
            r_new = L / math.tan(abs(dc_new))
            s = 1 if dc_new > 0 else -1
            ci = math.degrees(math.atan(L / (r_new - Tf / 2.0))) * s
            co = math.degrees(math.atan(L / (r_new + Tf / 2.0))) * s
        base_inner.append(bi)
        corr_inner.append(ci)
        corr_outer.append(co)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(req_wz, base_inner, "r--", lw=1.8, label="Baseline inner wheel cmd (exceeds ±14.99°!)")
    ax.plot(req_wz, corr_inner, "g-", lw=2.0, label="Corrected inner wheel cmd (max ±14.99°)")
    ax.plot(req_wz, corr_outer, "b-", lw=1.6, label="Corrected outer wheel cmd (exact ICR)")
    ax.axhline(14.989, color="k", ls=":", lw=1.2, label="URDF joint limit (±14.99°)")
    ax.axhline(-14.989, color="k", ls=":", lw=1.2)
    ax.axvline(0.10, color="orange", ls="--", lw=1.1, label="Task 14/15 test cmd (±0.10 rad/s)")
    ax.axvline(-0.10, color="orange", ls="--", lw=1.1)
    ax.set_xlabel("Requested /cmd_vel angular.z at v = 0.25 m/s (rad/s)")
    ax.set_ylabel("Individual steering command (deg)")
    ax.set_title("Task 15 — Individual Steering Joint Limit Compliance Across Commanded Yaw Rate", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(d / "steering_limits.png", dpi=140)
    plt.close(fig)

    # 4. physical_yaw_response.png
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 7.0), sharex=True)
    gyb0 = fval(base[0], "gt_yaw_deg")
    gyc0 = fval(corr[0], "gt_yaw_deg")
    ax0.plot(tb, [fval(r, "gt_yaw_deg") - gyb0 for r in base], "b-", lw=1.6, label="Baseline GT Δyaw (deg)")
    ax0.plot(tc, [fval(r, "gt_yaw_deg") - gyc0 for r in corr], "g--", lw=1.8, label="Corrected GT Δyaw (deg)")
    ax0.axhline(0, color="gray", lw=0.6)
    ax0.set_ylabel("Relative GT yaw (deg)")
    ax0.set_title("Physical Heading Response (Gazebo Ground Truth, Eval Only)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    ax1.plot(tb, [fval(r, "imu_gz_rads") for r in base], "b-", lw=1.3, alpha=0.85, label="Baseline /imu gyro_z (rad/s)")
    ax1.plot(tc, [fval(r, "imu_gz_rads") for r in corr], "g--", lw=1.5, label="Corrected /imu gyro_z (rad/s)")
    ax1.plot(tc, [fval(r, "cmd_w") for r in corr], "k:", lw=1.2, label="Commanded angular.z (rad/s)")
    ax1.axhline(0, color="gray", lw=0.6)
    ax1.set_ylabel("Yaw rate (rad/s)")
    ax1.set_xlabel("Relative simulation time (s)")
    ax1.set_title("Measured IMU Angular Velocity vs. Commanded Yaw Rate")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    fig.suptitle("Task 15 — Physical Yaw Response (Before vs. After Ackermann Fix)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(d / "physical_yaw_response.png", dpi=140)
    plt.close(fig)

    # Combined compact baseline_vs_corrected.csv
    with open(d / "baseline_vs_corrected.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(base[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(base)
        w.writerows(corr)

    print("Generated all 4 Task 15 plots and baseline_vs_corrected.csv.")


if __name__ == "__main__":
    main()
