#!/usr/bin/env python3
"""Turn the CSVs written by the chapter executables into PNGs in docs/img/.

Usage:  python3 tools/plot_all.py [results_dir] [img_dir]
Defaults: results/  and  docs/img/  relative to the repository root.
"""
import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
IMG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "docs", "img")
os.makedirs(IMG, exist_ok=True)

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#d9d9d9"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "font.size": 9.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8.5, "lines.linewidth": 1.4, "axes.prop_cycle": matplotlib.cycler(color=C),
})


def load(path):
    """Read a CSV into a dict of numpy arrays (text columns stay as lists)."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    out = {}
    for j, h in enumerate(head):
        col = [r[j] for r in body]
        try:
            out[h] = np.array([float(v) if v not in ("", "nan") else math.nan for v in col])
        except ValueError:
            out[h] = col
    return out


def save(fig, name):
    fig.tight_layout()
    p = os.path.join(IMG, name)
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(p, ROOT))


def bounds_plot(ax, t, val, lo, hi, label, color=C[0]):
    ax.fill_between(t, lo, hi, color=BAND, alpha=0.6, lw=0, label="95% bounds")
    ax.plot(t, val, color=color, lw=1.1, label=label)


def ch01():
    d = os.path.join(RES, "ch01")
    r = load(os.path.join(d, "run.csv"))
    t = r["t"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, key, title, col in zip(axs, ["lo", "ok", "hi"],
                                   ["Q too small (x0.01)", "Q matched (x1)", "Q too large (x100)"], [C[1], C[0], C[2]]):
        e = r["p_" + key] - r["p_true"]
        s = r["sp_" + key]
        ax.scatter(t, r["z"] - r["p_true"], s=4, color=AXIS, label="measurement error", zorder=1)
        ax.fill_between(t, -2 * s, 2 * s, color=col, alpha=0.18, lw=0, label="±2σ (filter)")
        ax.plot(t, e, color=col, label="estimate error")
        ax.set_title(title)
        ax.set_xlabel("time [s]")
        ax.set_ylim(-3.5, 3.5)
    axs[0].set_ylabel("position error [m]")
    axs[0].legend(loc="lower left")
    save(fig, "ch01_tuning_runs.png")

    c = load(os.path.join(d, "consistency.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    bounds_plot(axs[0], c["t"], c["anees"], c["nees_lo"], c["nees_hi"], "ANEES (dof 2)")
    bounds_plot(axs[1], c["t"], c["anis"], c["nis_lo"], c["nis_hi"], "ANIS (dof 1)", C[1])
    axs[0].set_title("Average NEES, 50 Monte Carlo runs")
    axs[1].set_title("Average NIS, 50 Monte Carlo runs")
    for ax in axs:
        ax.set_xlabel("time [s]")
        ax.legend(loc="upper right")
    save(fig, "ch01_consistency.png")

    tu = load(os.path.join(d, "tuning.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    axs[0].semilogx(tu["q_scale"], tu["rmse_p"], "o-", color=C[0], label="position [m]")
    axs[0].semilogx(tu["q_scale"], tu["rmse_v"], "s-", color=C[1], label="velocity [m/s]")
    axs[0].axvline(1.0, color=AXIS, ls="--", lw=1)
    axs[0].set_title("RMSE vs process-noise scale")
    axs[0].set_xlabel("Q_filter / Q_true")
    axs[0].legend()
    axs[1].fill_between(tu["q_scale"], tu["nees_lo"], tu["nees_hi"], color=BAND, alpha=0.7, lw=0, label="95% bounds")
    axs[1].loglog(tu["q_scale"], tu["anees"], "o-", color=C[0], label="ANEES (dof 2)")
    axs[1].axvline(1.0, color=AXIS, ls="--", lw=1)
    axs[1].set_title("Consistency vs process-noise scale")
    axs[1].set_xlabel("Q_filter / Q_true")
    axs[1].legend()
    save(fig, "ch01_tuning_sweep.png")


def ch02():
    d = os.path.join(RES, "ch02")
    r = load(os.path.join(d, "run.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    ax = axs[0]
    w = r["t"] <= 15.0  # the first 15 s show the start-up transient
    ax.scatter(r["zx"][w], r["zy"][w], s=5, color=AXIS, label="measurements")
    ax.plot(r["px"][w], r["py"][w], color=INK, lw=1.6, label="truth")
    ax.plot(r["kf_px"][w], r["kf_py"][w], color=C[0], label="Kalman filter")
    ax.plot(r["ss_px"][w], r["ss_py"][w], color=C[1], lw=1.0, ls="--", label="steady-state gain")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("2D constant-acceleration target, first 15 s")
    ax.legend(loc="best")
    ax = axs[1]
    t = r["t"]
    for i, (k, lab) in enumerate([("p", "position gain"), ("v", "velocity gain [1/s]"), ("a", "accel gain [1/s²]")]):
        ax.plot(t, r["K_" + k], color=C[i], label=f"K {lab}")
        ax.axhline(r["Kss_" + k][0], color=C[i], ls=":", lw=1.2)
    ax.set_xlim(0, 15)
    ax.set_yscale("log")
    ax.set_xlabel("time [s]")
    ax.set_title("Time-varying gain → Riccati steady state (dotted)")
    ax.legend()
    save(fig, "ch02_tracking_gain.png")

    c = load(os.path.join(d, "consistency.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.3))
    bounds_plot(axs[0], c["t"], c["anees"], c["nees_lo"], c["nees_hi"], "ANEES (dof 6)")
    bounds_plot(axs[1], c["t"], c["anis"], c["nis_lo"], c["nis_hi"], "ANIS (dof 2)", C[1])
    axs[0].set_title("Average NEES, 50 runs")
    axs[1].set_title("Average NIS, 50 runs")
    axs[2].plot(c["t"], c["rmse_pos_kf"], color=C[0], label="Kalman filter")
    axs[2].plot(c["t"], c["rmse_pos_ss"], color=C[1], label="steady-state gain")
    axs[2].set_xlim(0, 20)
    axs[2].set_title("Position RMSE over 50 runs")
    axs[2].set_ylabel("[m]")
    for ax in axs:
        ax.set_xlabel("time [s]")
        ax.legend(loc="upper right")
    save(fig, "ch02_consistency.png")


def ellipse(cx, cy, pxx, pxy, pyy, n_sigma=3.0):
    P = np.array([[pxx, pxy], [pxy, pyy]])
    w, V = np.linalg.eigh(P)
    a = np.linspace(0, 2 * np.pi, 60)
    pts = V @ (n_sigma * np.sqrt(np.maximum(w, 0))[:, None] * np.vstack([np.cos(a), np.sin(a)]))
    return cx + pts[0], cy + pts[1]


def ch03():
    d = os.path.join(RES, "ch03")
    r = load(os.path.join(d, "run.csv"))
    lm = load(os.path.join(d, "landmarks.csv"))
    fig = plt.figure(figsize=(12, 5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])
    ax = fig.add_subplot(gs[:, 0])
    ax.plot(r["drx"], r["dry"], color=C[1], lw=1.0, ls="--", label="dead reckoning")
    ax.plot(r["x"], r["y"], color=INK, lw=1.6, label="truth")
    ax.plot(r["ex"], r["ey"], color=C[0], label="EKF")
    for k in range(0, len(r["t"]), 60):
        ex, ey = ellipse(r["ex"][k], r["ey"][k], r["Pxx"][k], r["Pxy"][k], r["Pyy"][k])
        ax.plot(ex, ey, color=C[0], lw=0.8, alpha=0.8)
    ax.scatter(lm["x"], lm["y"], marker="^", s=70, color=C[2], edgecolor="white", zorder=5, label="landmarks")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("Range-bearing EKF (3σ ellipses every 6 s)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", fontsize=8)
    t = r["t"]
    ex = r["ex"] - r["x"]
    sx = np.sqrt(r["Pxx"])
    eth = np.degrees(np.arctan2(np.sin(r["eth"] - r["th"]), np.cos(r["eth"] - r["th"])))
    sth = np.degrees(np.sqrt(r["Ptt"]))
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.fill_between(t, -3 * sx, 3 * sx, color=C[0], alpha=0.18, lw=0, label="±3σ")
    ax1.plot(t, ex, color=C[0], lw=1.0, label="x error")
    ax1.set_ylabel("[m]")
    ax1.set_title("x error with filter-reported 3σ")
    ax1.legend(loc="upper right", ncol=2)
    ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
    ax2.fill_between(t, -3 * sth, 3 * sth, color=C[1], alpha=0.18, lw=0, label="±3σ")
    ax2.plot(t, eth, color=C[1], lw=1.0, label="heading error")
    ax2.set_ylabel("[deg]")
    ax2.set_xlabel("time [s]")
    ax2.set_title("heading error with filter-reported 3σ")
    ax2.legend(loc="upper right", ncol=2)
    save(fig, "ch03_localisation.png")

    c = load(os.path.join(d, "consistency.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    bounds_plot(axs[0], c["t"], c["anees"], c["nees_lo"], c["nees_hi"], "ANEES (dof 3)")
    m = ~np.isnan(c["anis"])
    axs[1].fill_between(c["t"][m], c["nis_lo"][m], c["nis_hi"][m], color=BAND, alpha=0.6, lw=0, label="95% bounds")
    axs[1].plot(c["t"][m], c["anis"][m], ".", ms=3, color=C[1], label="ANIS (dof 2, per landmark)")
    axs[0].set_title("Average NEES, 50 runs")
    axs[1].set_title("Average NIS at measurement epochs")
    for ax in axs:
        ax.set_xlabel("time [s]")
        ax.legend(loc="upper right")
    save(fig, "ch03_consistency.png")


def ch04():
    d = os.path.join(RES, "ch04")
    r = load(os.path.join(d, "run.csv"))
    t = r["t"]
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True)
    for ax, key, lab in [(axs[0], "th", "θ [rad]"), (axs[1], "om", "ω [rad/s]")]:
        s = r["s" + key]
        ax.fill_between(t, r["e" + key] - 2 * s, r["e" + key] + 2 * s, color=C[0], alpha=0.2, lw=0, label="EKF ±2σ")
        ax.plot(t, r[key], color=INK, lw=1.4, label="truth")
        ax.plot(t, r["e" + key], color=C[0], lw=1.0, ls="--", label="EKF")
        ax.set_ylabel(lab)
    axs[0].set_title("Damped pendulum, EKF with z = L sin θ at 10 Hz")
    axs[0].legend(loc="upper right", ncol=3)
    axs[1].set_xlabel("time [s]")
    save(fig, "ch04_pendulum.png")

    c = load(os.path.join(d, "consistency.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    bounds_plot(axs[0], c["t"], c["anees"], c["nees_lo"], c["nees_hi"], "ANEES (dof 2)")
    m = ~np.isnan(c["anis"])
    axs[1].fill_between(c["t"][m], c["nis_lo"][m], c["nis_hi"][m], color=BAND, alpha=0.6, lw=0, label="95% bounds")
    axs[1].plot(c["t"][m], c["anis"][m], color=C[1], lw=1.0, label="ANIS (dof 1)")
    axs[0].set_title("Average NEES, 50 runs")
    axs[1].set_title("Average NIS, 50 runs")
    for ax in axs:
        ax.set_xlabel("time [s]")
        ax.legend(loc="upper right")
    save(fig, "ch04_consistency.png")


def ch05():
    d = os.path.join(RES, "ch05")
    u = load(os.path.join(d, "ut_demo.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, k, title in [(axs[0], "mean", "Mean of L·sin θ,  θ ~ N(1.2, σ²)"), (axs[1], "std", "Std of L·sin θ")]:
        ax.plot(u["sigma"], u[k + "_true"], color=INK, lw=2.0, label="exact")
        ax.plot(u["sigma"], u[k + "_lin"], color=C[1], ls="--", label="linearisation (EKF)")
        ax.plot(u["sigma"], u[k + "_ut"], color=C[0], ls="-.", label="unscented transform (UKF)")
        ax.set_xlabel("input σ [rad]")
        ax.set_title(title)
        ax.legend()
    save(fig, "ch05_unscented_transform.png")

    fig, axs = plt.subplots(1, 2, figsize=(12, 3.4))
    for ax, sc in zip(axs, ["nominal", "harsh"]):
        c = load(os.path.join(d, f"consistency_{sc}.csv"))
        ax.fill_between(c["t"], c["nees_lo"], c["nees_hi"], color=BAND, alpha=0.6, lw=0, label="95% bounds")
        ax.plot(c["t"], c["anees_ekf"], color=C[1], lw=1.0, label="EKF")
        ax.plot(c["t"], c["anees_ukf"], color=C[0], lw=1.0, label="UKF")
        ax.set_ylim(0, None)
        ax.set_xlabel("time [s]")
        ax.set_title(f"ANEES (dof 2), {sc} scenario, 50 runs")
        ax.legend(loc="upper right")
    save(fig, "ch05_consistency.png")

    r = load(os.path.join(d, "run_harsh.csv"))
    fig, ax = plt.subplots(figsize=(11, 3.4))
    t = r["t"]
    ax.plot(t, r["th"], color=INK, lw=1.6, label="truth")
    ax.plot(t, r["ekf_th"], color=C[1], lw=1.0, label="EKF")
    ax.plot(t, r["ukf_th"], color=C[0], lw=1.0, label="UKF")
    ax.set_xlim(0, 10)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("θ [rad]")
    ax.set_title("Harsh scenario (large prior, 2 Hz measurements), one run")
    ax.legend(loc="upper right", ncol=3)
    save(fig, "ch05_harsh_run.png")


def ch06():
    d = os.path.join(RES, "ch06")
    r = load(os.path.join(d, "run.csv"))
    t = r["t"]
    fig = plt.figure(figsize=(12, 4.4))
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(r["p_x"], r["p_y"], color=INK, lw=1.8, label="truth")
    ax.plot(r["ep_x"], r["ep_y"], color=C[0], lw=1.0, label="ESKF")
    ax.scatter(r["gps_x"], r["gps_y"], s=4, color=C[1], alpha=0.5, label="GPS (5 Hz)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("east [m]")
    ax.set_ylabel("north [m]")
    ax.set_title("Figure-8 trajectory")
    ax.legend(loc="upper right")
    ax = fig.add_subplot(1, 2, 2)
    for i, a in enumerate("xyz"):
        e = r[f"ep_{a}"] - r[f"p_{a}"]
        ax.plot(t, e, color=C[i], lw=1.0, label=f"{a} error")
        ax.plot(t, 3 * r[f"sp_{a}"], color=C[i], lw=0.8, ls=":")
        ax.plot(t, -3 * r[f"sp_{a}"], color=C[i], lw=0.8, ls=":")
    ax.axvspan(70, 80, color=BAND, alpha=0.5, lw=0, label="GPS outage")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("[m]")
    ax.set_title("Position error and ±3σ (dotted)")
    ax.legend(loc="upper left", ncol=2)
    save(fig, "ch06_trajectory.png")

    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    for i, (a, lab) in enumerate(zip("xyz", ["roll", "pitch", "yaw"])):
        axs[0].plot(t, r[f"dth_{a}"], color=C[i], lw=1.0, label=f"{lab} (body {a})")
        axs[0].plot(t, 3 * r[f"sth_{a}"], color=C[i], lw=0.8, ls=":")
        axs[0].plot(t, -3 * r[f"sth_{a}"], color=C[i], lw=0.8, ls=":")
    axs[0].set_ylim(-6, 6)
    axs[0].set_ylabel("δθ [deg]")
    axs[0].set_title("Attitude error (local rotation vector) and ±3σ")
    axs[0].legend(loc="upper right", ncol=3)
    for i, a in enumerate("xyz"):
        axs[1].plot(t, r[f"ba_{a}"], color=C[i], lw=1.6, alpha=0.5)
        axs[1].plot(t, r[f"eba_{a}"], color=C[i], lw=1.0, ls="--", label=f"b_a {a}")
        axs[2].plot(t, r[f"bg_{a}"], color=C[i], lw=1.6, alpha=0.5)
        axs[2].plot(t, r[f"ebg_{a}"], color=C[i], lw=1.0, ls="--", label=f"b_g {a}")
    axs[1].set_ylabel("[m/s²]")
    axs[1].set_title("Accelerometer bias: truth (solid) vs estimate (dashed)")
    axs[2].set_ylabel("[deg/s]")
    axs[2].set_title("Gyro bias: truth (solid) vs estimate (dashed)")
    axs[1].legend(loc="upper right", ncol=3)
    axs[2].legend(loc="upper right", ncol=3)
    axs[2].set_xlabel("time [s]")
    save(fig, "ch06_attitude_bias.png")

    c = load(os.path.join(d, "consistency.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.3))
    bounds_plot(axs[0], c["t"], c["anees"], c["nees_lo"], c["nees_hi"], "ANEES (dof 15)")
    axs[1].fill_between(c["t"], c["nees3_lo"], c["nees3_hi"], color=BAND, alpha=0.6, lw=0, label="95% bounds")
    axs[1].plot(c["t"], c["anees_pos"], color=C[0], lw=1.0, label="position (dof 3)")
    axs[1].plot(c["t"], c["anees_att"], color=C[1], lw=1.0, label="attitude (dof 3)")
    m = ~np.isnan(c["anis"])
    axs[2].fill_between(c["t"][m], c["nis_lo"][m], c["nis_hi"][m], color=BAND, alpha=0.6, lw=0, label="95% bounds")
    axs[2].plot(c["t"][m], c["anis"][m], ".", ms=2.5, color=C[2], label="ANIS (dof 6)")
    axs[0].set_title("Full-state ANEES, 50 runs")
    axs[1].set_title("Block ANEES, 50 runs")
    axs[2].set_title("GPS ANIS, 50 runs")
    for ax in axs:
        ax.axvspan(70, 80, color=BAND, alpha=0.3, lw=0)
        ax.set_xlabel("time [s]")
        ax.legend(loc="upper right")
    save(fig, "ch06_consistency.png")


if __name__ == "__main__":
    for fn in (ch01, ch02, ch03, ch04, ch05, ch06):
        if os.path.isdir(os.path.join(RES, fn.__name__)):
            fn()
        else:
            print("skip", fn.__name__, "(no results)")
