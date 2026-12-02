"""
experiments/generate_report_data.py

Produce every figure and the results table from saved data only
(data/results/*.csv, data/trajectories/*.json, models/ppo_berthing/*). It never
re-runs experiments, so figures always match the stored numbers.

    python experiments/generate_report_data.py

Figures -> reports/figures/fig01..fig12.png, table -> reports/results_table.md
Colours: PPO = blue #2a78d6 (solid), PID = orange #eb6834 (dashed); palette
validated for colour-vision deficiency; line style is a second, colour-free cue.
"""

from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RES = ROOT / "data" / "results"
TRAJ = ROOT / "data" / "trajectories"
FIG = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models" / "ppo_berthing"

STYLE = {"PPO": dict(color="#2a78d6", ls="-"), "PID": dict(color="#eb6834", ls="--")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "lines.linewidth": 2.0, "legend.frameon": False,
})


def load_traj(sid: str, ctrl: str) -> dict | None:
    p = TRAJ / f"{sid}_{ctrl}_s0.json"
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("saved", name)


def draw_quay(ax, x_text: float = -380) -> None:
    ax.axvspan(0, 60, color="#d9d8d3", zorder=0)
    ax.axvline(0, color=MUTED, lw=1.5)
    ax.text(3, x_text, "QUAY", color=MUTED, rotation=90, fontsize=9)


def hull_outline(x: float, y: float, psi: float, L: float = 100.0, B: float = 16.0) -> np.ndarray:
    """Plan-view outline (East, North) of the ship at centre (x North, y East), heading psi."""
    pts = np.array([[L / 2, 0], [L / 2 - 18, B / 2], [-L / 2, B / 2], [-L / 2, -B / 2], [L / 2 - 18, -B / 2], [L / 2, 0]])
    c, s_ = math.cos(psi), math.sin(psi)
    north = x + pts[:, 0] * c - pts[:, 1] * s_
    east = y + pts[:, 0] * s_ + pts[:, 1] * c
    return np.column_stack([east, north])


def fig_trajectories() -> None:
    """Top row: whole approach. Bottom row: final 150 s drawn to scale with hull outlines every 30 s."""
    sids = [("S1", "Calm"), ("S4", "Wind 15 kn onshore"), ("S8", "Wind 15 kn + current 1.0 kn")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 10), gridspec_kw={"height_ratios": [1.25, 1]})
    for col, (sid, title) in enumerate(sids):
        top, bot = axes[0, col], axes[1, col]
        draw_quay(top)
        draw_quay(bot, x_text=-60)
        for ax in (top, bot):
            ax.add_patch(plt.Rectangle((-16, -60), 16, 120, fill=True, fc="#0ca30c", alpha=0.10, ec="#0ca30c", ls=":", lw=1))
        for ctrl in ("PPO", "PID"):
            d = load_traj(sid, ctrl)
            if d is None:
                continue
            s = {k: np.array(v, dtype=float) for k, v in d["samples"].items() if k in ("t", "x", "y", "psi")}
            out = d["outcome"]["outcome"]
            top.plot(s["y"], s["x"], label=f"{ctrl}: {out.replace('_', ' ')}", **STYLE[ctrl])
            bot.plot(s["y"], s["x"], **STYLE[ctrl], lw=1.2)
            t_end = s["t"][-1]
            for tk in np.arange(max(0.0, t_end - 150), t_end + 0.1, 30.0):
                i = int(np.argmin(np.abs(s["t"] - tk)))
                o = hull_outline(s["x"][i], s["y"][i], s["psi"][i])
                last = i == len(s["t"]) - 1
                bot.plot(o[:, 0], o[:, 1], color=STYLE[ctrl]["color"], ls=STYLE[ctrl]["ls"],
                         lw=1.6 if last else 0.8, alpha=1.0 if last else 0.45)
            marker = "o" if out == "success" else "X"
            bot.plot(s["y"][-1], s["x"][-1], marker, color=STYLE[ctrl]["color"], ms=8, mec="#fcfcfb")
        top.set(title=f"{sid}: {title}", xlabel="East y [m]", xlim=(-120, 40))
        top.legend(loc="lower right", fontsize=8)
        ends = [np.array(load_traj(sid, c)["samples"]["x"], dtype=float)[-1] for c in ("PPO", "PID") if load_traj(sid, c)]
        lo, hi = min([-140.0] + [e - 120 for e in ends]), max([90.0] + [e + 70 for e in ends])
        bot.set(xlabel="East y [m]", xlim=(-90, 30), ylim=(lo, hi), aspect="equal",
                title="Final 150 s to scale (outline every 30 s)")
    axes[0, 0].set_ylabel("North x [m]")
    axes[1, 0].set_ylabel("North x [m]")
    fig.suptitle("Fig. 1  Ship tracks of one test episode (seed 20000). Green box = berth: the ship's "
                 "footprint ± 10 m along the quay.  ● success  ✕ failure", fontsize=10)
    save(fig, "fig01_trajectories.png")


def fig_timeseries() -> None:
    specs = [("psi", "Heading [deg]", np.degrees, "fig02_heading.png", "Fig. 2  Heading", (-5, 5)),
             ("u", "Surge velocity u [m/s]", lambda a: a, "fig03_surge.png", "Fig. 3  Surge velocity", None),
             ("v", "Sway velocity v [m/s]", lambda a: a, "fig04_sway.png", "Fig. 4  Sway velocity", None),
             ("r", "Yaw rate r [deg/s]", np.degrees, "fig05_yaw_rate.png", "Fig. 5  Yaw rate", (-0.2, 0.2))]
    sid = "S8"
    for key, ylabel, f, name, title, band in specs:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        if band:
            ax.axhspan(*band, color="#0ca30c", alpha=0.10, lw=0)
            ax.text(5, band[1], " berthing tolerance", color=MUTED, fontsize=8, va="bottom")
        for ctrl in ("PPO", "PID"):
            d = load_traj(sid, ctrl)
            if d is None:
                continue
            s = d["samples"]
            y = f(np.array(s[key], dtype=float))
            ax.plot(s["t"], y, label=f"{ctrl} ({d['outcome']['outcome'].replace('_', ' ')})", **STYLE[ctrl])
            ax.plot(s["t"][-1], y[-1], "o" if d["outcome"]["outcome"] == "success" else "X",
                    color=STYLE[ctrl]["color"], ms=7, mec="#fcfcfb")
        ax.set(xlabel="Time [s]", ylabel=ylabel, title=f"{title} - S8 (wind 15 kn + current 1.0 kn), seed 20000")
        ax.legend(fontsize=8)
        save(fig, name)


def fig_braking() -> None:
    """Along-quay speed vs distance still to go (x_target - x), first 5 test seeds of S8 and R3.
    If PPO overshoots because it brakes too late, its curves stay higher near the berth and cross 0 m with speed."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (sid, title) in zip(axes, (("S8", "S8: wind 15 kn + current 1.0 kn"), ("R3", "R3: plant mismatch (+20 % mass)"))):
        for ctrl in ("PPO", "PID"):
            for k in range(5):
                p = TRAJ / f"{sid}_{ctrl}_s{k}.json"
                if not p.exists():
                    continue
                d = json.loads(p.read_text())
                s = {key: np.array(d["samples"][key], dtype=float) for key in ("x", "u", "v", "psi")}
                xdot = s["u"] * np.cos(s["psi"]) - s["v"] * np.sin(s["psi"])
                togo = d["metadata"]["berth"]["target"]["x"] - s["x"]
                ax.plot(togo, xdot, alpha=0.75, lw=1.4, label=ctrl if k == 0 else None, **STYLE[ctrl])
                end = "o" if d["outcome"]["outcome"] == "success" else "X"
                ax.plot(togo[-1], xdot[-1], end, color=STYLE[ctrl]["color"], ms=6, mec="#fcfcfb")
        ax.axvline(0, color=MUTED, lw=1)
        ax.axvspan(-10, 10, color="#0ca30c", alpha=0.08, lw=0)
        ax.set(title=title, xlabel="Distance still to go along the quay [m] (negative = past the target)", xlim=(150, -40))
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Speed along the quay [m/s]")
    fig.suptitle("Fig. 13  Braking behaviour near the berth, 5 test episodes each (● success  ✕ failure; green = ±10 m tolerance)", fontsize=10)
    save(fig, "fig13_braking.png")


def fig_distribution(df: pd.DataFrame) -> None:
    """Every contact as one dot: shows spread and outliers that means hide."""
    sids = list(dict.fromkeys(df["scenario"]))
    fig, ax = plt.subplots(figsize=(12, 4.2))
    rng = np.random.default_rng(0)
    for i, sid in enumerate(sids):
        for k, ctrl in enumerate(("PPO", "PID")):
            g = df[(df.scenario == sid) & (df.controller == ctrl) & df.outcome.isin(["success", "hard_contact"])]
            xs = i + (k - 0.5) * 0.36 + rng.uniform(-0.1, 0.1, len(g))
            filled = ctrl == "PPO"
            ax.scatter(xs, g["lateral_impact_speed"].clip(lower=0.006), s=12, label=ctrl if i == 0 else None,
                       facecolors=STYLE[ctrl]["color"] if filled else "none", edgecolors=STYLE[ctrl]["color"], lw=0.8)
    ax.axhline(0.15, color=MUTED, ls=":", lw=1)
    ax.text(len(sids) - 0.5, 0.152, "lateral limit 0.15 m/s", color=MUTED, fontsize=8, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.005, 1.5)
    ax.set_xticks(range(len(sids)), sids)
    ax.set(ylabel="Lateral impact speed [m/s] (log scale)",
           title="Fig. 12  Lateral impact speed of every contact (PPO filled, PID hollow)")
    ax.legend()
    save(fig, "fig12_impact_distribution.png")


def bar_by_scenario(summ: pd.DataFrame, col: str, ylabel: str, title: str, name: str, ci: str | None = None,
                    scale: float = 1.0) -> None:
    sids = list(dict.fromkeys(summ["scenario"]))
    x = np.arange(len(sids))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, ctrl in enumerate(("PPO", "PID")):
        g = summ[summ.controller == ctrl].set_index("scenario").loc[sids]
        vals = g[col].to_numpy(dtype=float) * scale
        if ci == "wilson":
            err = np.vstack([vals - g["success_ci_low"] * scale, g["success_ci_high"] * scale - vals])
        elif ci:
            err = g[ci].to_numpy(dtype=float) * scale
        else:
            err = None
        ax.bar(x + (i - 0.5) * w, np.nan_to_num(vals), w - 0.04, yerr=err, capsize=2, label=ctrl,
               color=STYLE[ctrl]["color"], hatch=None if ctrl == "PPO" else "//", edgecolor="#fcfcfb",
               error_kw=dict(ecolor=MUTED, lw=1))
    ax.set_xticks(x, sids)
    ax.set(ylabel=ylabel, title=title)
    ax.legend()
    for prefix, label, shade in (("U", "unseen conditions", "#f1f0ec"), ("R", "robustness tests", "#e9edf2")):
        idx = [i for i, s in enumerate(sids) if s.startswith(prefix)]
        if idx:
            ax.axvspan(min(idx) - 0.5, max(idx) + 0.5, color=shade, zorder=0)
            ax.text(min(idx) - 0.4, ax.get_ylim()[1] * 0.97, label, color=MUTED, fontsize=8, va="top")
    save(fig, name)


def fig_vs_disturbance(summ: pd.DataFrame) -> None:
    for sids, xs, xlabel, name, title in (
            (["S1", "S2", "S3", "S4", "U1"], [0, 5, 10, 15, 22], "Onshore wind speed [kn]", "fig09_vs_wind.png",
             "Fig. 9  Performance vs onshore wind (22 kn is outside training)"),
            (["S1", "S5", "S6", "U2"], [0, 0.5, 1.0, 1.4], "Current speed [kn] (toward 030 deg)", "fig10_vs_current.png",
             "Fig. 10  Performance vs current (1.4 kn is outside training)")):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
        for ctrl in ("PPO", "PID"):
            g = summ[summ.controller == ctrl].set_index("scenario").loc[sids]
            a1.plot(xs, g["success_rate"] * 100, marker="o", ms=6, label=ctrl, **STYLE[ctrl])
            a2.errorbar(xs, g["resultant_impact_speed_mean"], yerr=g["resultant_impact_speed_ci"], marker="o", ms=6,
                        capsize=3, label=ctrl, **STYLE[ctrl])
        a1.set(xlabel=xlabel, ylabel="Success rate [%]", ylim=(-5, 105), title="Berthing success")
        a2.set(xlabel=xlabel, ylabel="Mean impact speed [m/s]", title="Impact speed (all contacts, 95 % CI)")
        a2.axhline(0.15, color=MUTED, lw=1, ls=":")
        a2.text(xs[0], 0.155, "lateral limit 0.15 m/s", color=MUTED, fontsize=8)
        a1.legend()
        fig.suptitle(title, fontsize=10)
        save(fig, name)


def fig_training() -> None:
    val = MODEL_DIR / "validation.csv"
    mons = sorted(glob.glob(str(MODEL_DIR / "monitor" / "*.monitor.csv")))
    if not val.exists() or not mons:
        print("training logs not found - skipping fig11")
        return
    frames = []
    for f in mons:
        d = pd.read_csv(f, skiprows=1)
        frames.append(d)
    m = pd.concat(frames).sort_values("t")
    m["steps"] = (m["l"].cumsum())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    roll = m["r"].rolling(200, min_periods=20).mean()
    a1.plot(m["steps"] / 1e6, roll, color=STYLE["PPO"]["color"])
    a1.set(xlabel="Environment steps [millions]", ylabel="Episode return (rolling mean of 200)",
           title="Training episodes (random conditions)")
    v = pd.read_csv(val)
    a2.plot(v["timesteps"] / 1e6, v["success_rate"] * 100, marker="o", ms=5, color=STYLE["PPO"]["color"])
    a2.set(xlabel="Environment steps [millions]", ylabel="Success rate [%]", ylim=(-5, 105),
           title="Validation (30 fixed seeds, deterministic policy)")
    fig.suptitle("Fig. 11  PPO training progress (training/validation data - NOT the final test)", fontsize=10)
    save(fig, "fig11_training.png")


def results_table(summ: pd.DataFrame) -> None:
    def fmt(m, h, d=3):
        if not np.isfinite(m):
            return "-"
        return f"{m:.{d}f} ± {h:.{d}f}" if np.isfinite(h) else f"{m:.{d}f}"
    lines = ["| Scenario | Ctrl | Success % [95 % CI] | Collision % | Impact speed, all contacts [m/s] | "
             "Lateral impact [m/s] | Position error, successes [m] | Time to berth [s] | Effort |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        lines.append(
            f"| {r.scenario} {r.label} | {r.controller} | {100 * r.success_rate:.0f} "
            f"[{100 * r.success_ci_low:.0f}-{100 * r.success_ci_high:.0f}] | {100 * r.collision_rate:.0f} | "
            f"{fmt(r.resultant_impact_speed_mean, r.resultant_impact_speed_ci)} | "
            f"{fmt(r.lateral_impact_speed_mean, r.lateral_impact_speed_ci)} | "
            f"{fmt(r.position_error_success_mean, r.position_error_success_ci, 2)} | "
            f"{fmt(r.time_to_berth_mean, r.time_to_berth_ci, 0)} | {fmt(r.control_effort_mean, r.control_effort_ci, 0)} |")
    (ROOT / "reports" / "results_table.md").write_text(
        "Values: mean ± half-width of 95 % confidence interval (t-distribution); success CI: Wilson.\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8")
    print("saved results_table.md")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(RES / "summary.csv")
    episodes = pd.read_csv(RES / "episodes.csv")
    fig_trajectories()
    fig_distribution(episodes)
    fig_braking()
    fig_timeseries()
    bar_by_scenario(summ, "resultant_impact_speed_mean", "Mean impact speed [m/s]",
                    "Fig. 6  Impact speed at first contact (all contacts, 95 % CI)", "fig06_impact_speed.png",
                    ci="resultant_impact_speed_ci")
    bar_by_scenario(summ, "position_error_success_mean", "Mean |along-quay error| [m]",
                    "Fig. 7  Position error of successful berthings (95 % CI)", "fig07_position_error.png",
                    ci="position_error_success_ci")
    bar_by_scenario(summ, "success_rate", "Success rate [%]", "Fig. 8  Berthing success rate (95 % Wilson CI)",
                    "fig08_success_rate.png", ci="wilson", scale=100)
    fig_vs_disturbance(summ)
    fig_training()
    results_table(summ)


if __name__ == "__main__":
    main()
