"""
scripts/run_manoeuvres.py

Standard manoeuvring trials for the HV-100 simulator, compared with the
IMO Standards for Ship Manoeuvrability (Resolution MSC.137(76), 2002).

IMPORTANT: this is a PLAUSIBILITY CHECK of a hypothetical model, not a
certification. Meeting the IMO numbers only shows that the simulated ship
behaves in the same broad range as real ships are required to.

Run from the repository root:
    python scripts/run_manoeuvres.py
Outputs:
    data/results/milestone2/manoeuvres.png
    data/results/milestone2/integrator_comparison.png
    data/results/milestone2/manoeuvre_summary.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed; saves files
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.ship_model import ActuatorCommand, ActuatorState, ShipModel, simulate  # noqa: E402

DEG = math.pi / 180.0
OUT = ROOT / "data" / "results" / "milestone2"


def approach_speed(model: ShipModel) -> float:
    """Steady speed at full ahead thrust, straight course (our 'service speed')."""
    model.reset()
    T = model.vessel.max_thrust_ahead
    h = simulate(model, lambda s: ActuatorCommand(0.0, T, 0.0), 4000.0)
    return float(h["u"][-1])


def start_at_speed(model: ShipModel, U0: float) -> None:
    model.reset(nu=[U0, 0.0, 0.0], actuators=ActuatorState(0.0, model.vessel.max_thrust_ahead, 0.0))


def turning_circle(model: ShipModel, U0: float, rudder_deg: float = 35.0) -> dict:
    start_at_speed(model, U0)
    T = model.vessel.max_thrust_ahead
    h = simulate(model, lambda s: ActuatorCommand(rudder_deg * DEG, T, 0.0), 900.0)
    heading = np.unwrap(h["psi"])
    i90 = int(np.argmax(heading >= math.pi / 2))
    i180 = int(np.argmax(heading >= math.pi))
    steady = slice(-1000, None)
    return {
        "history": h,
        "advance_m": float(h["x"][i90]),
        "tactical_diameter_m": float(h["y"][i180]),
        # steady turn: radius = speed / yaw rate
        "steady_turning_diameter_m": float(2.0 * np.mean(np.hypot(h["u"][steady], h["v"][steady]))
                                           / np.mean(np.abs(h["r"][steady]))),
        "steady_speed_ms": float(np.mean(np.hypot(h["u"][steady], h["v"][steady]))),
    }


def initial_turning(model: ShipModel, U0: float) -> float:
    """Distance travelled when heading has changed 10 deg after 10 deg rudder."""
    start_at_speed(model, U0)
    T = model.vessel.max_thrust_ahead
    h = simulate(model, lambda s: ActuatorCommand(10 * DEG, T, 0.0), 300.0,
                 stop_fn=lambda s: s["psi"] >= 10 * DEG)
    return float(np.sum(np.hypot(h["u"], h["v"])[:-1]) * model.dt)


def zigzag(model: ShipModel, U0: float, angle_deg: float) -> dict:
    start_at_speed(model, U0)
    T = model.vessel.max_thrust_ahead
    a = angle_deg * DEG
    mode = {"sign": +1.0}

    def cmd(s):
        if mode["sign"] > 0 and s["psi"] >= a:
            mode["sign"] = -1.0
        elif mode["sign"] < 0 and s["psi"] <= -a:
            mode["sign"] = +1.0
        return ActuatorCommand(mode["sign"] * a, T, 0.0)

    h = simulate(model, cmd, 600.0)
    psi = np.degrees(h["psi"])
    # Rudder reversals happen when heading crosses +a, then -a, then +a ...
    # 1st overshoot = peak heading between 1st and 2nd reversal, minus a.
    # 2nd overshoot = trough between 2nd and 3rd reversal, beyond -a.
    rev1 = int(np.argmax(psi >= angle_deg))
    rev2 = rev1 + int(np.argmax(psi[rev1:] <= -angle_deg))
    rev3 = rev2 + int(np.argmax(psi[rev2:] >= angle_deg))
    first_over = float(psi[rev1:rev2].max() - angle_deg)
    second_over = float(-angle_deg - psi[rev2:rev3].min())
    return {"history": h, "first_overshoot_deg": first_over, "second_overshoot_deg": second_over}


def crash_stop(model: ShipModel, U0: float) -> dict:
    start_at_speed(model, U0)
    T_astern = -model.vessel.max_thrust_astern
    h = simulate(model, lambda s: ActuatorCommand(0.0, T_astern, 0.0), 2000.0,
                 stop_fn=lambda s: s["u"] <= 0.0)
    track = float(np.sum(np.hypot(h["u"], h["v"])[:-1]) * model.dt)
    return {"history": h, "track_reach_m": track, "time_to_stop_s": float(h["t"][-1])}


def low_speed_stop(model: ShipModel, U0: float = 4 * 0.5144) -> dict:
    """Berthing-relevant: from 4 kn with engine stopped, apply full astern."""
    model.reset(nu=[U0, 0.0, 0.0])
    T_astern = -model.vessel.max_thrust_astern
    h = simulate(model, lambda s: ActuatorCommand(0.0, T_astern, 0.0), 1000.0,
                 stop_fn=lambda s: s["u"] <= 0.0)
    return {"history": h, "distance_m": float(h["x"][-1]), "time_s": float(h["t"][-1])}


def lateral_translation(model: ShipModel) -> dict:
    """Low-speed check (berthing regime): push the ship sideways with bow + stern thrusters,
    holding heading with a simple PD on the differential thrust (as a DP system would).
    Terminal sway speed must match the cross-flow-drag balance F = 1/2 rho T C_d L v^2."""
    p, v_ = model.p, model.vessel
    F_total = 2 * v_.max_stern_thrust * 0.9                 # leave margin for heading control
    Iz = p.M[2, 2]
    w = 0.05                                                 # rad/s heading-hold bandwidth

    def cmd(s):
        N = -Iz * (w ** 2 * s["psi"] + 2 * 0.9 * w * s["r"])   # PD yaw moment
        eta = model.bow_thruster_effectiveness(s["u"])
        # solve F_b + F_s = F_total, x_b F_b + x_s F_s = N
        F_b = (N - p.x_stern_thruster * F_total) / (p.x_bow_thruster - p.x_stern_thruster)
        F_s = F_total - F_b
        return ActuatorCommand(0.0, 0.0, F_b / eta, F_s / eta)

    model.reset()
    h = simulate(model, cmd, 600.0)
    k = 0.5 * model.fluid.rho_water * v_.draft * v_.crossflow_drag_coefficient * v_.length
    v_analytic = math.sqrt(F_total / k)
    t20 = float(h["t"][np.argmax(h["y"] >= 20.0)]) if h["y"].max() >= 20 else float("nan")
    return {"history": h, "lateral_force_N": F_total, "terminal_sway_sim_ms": float(h["v"][-1]),
            "terminal_sway_analytic_ms": v_analytic, "time_to_translate_20m_s": t20,
            "max_abs_heading_change_deg": float(np.degrees(np.max(np.abs(h["psi"]))))}


def rudder_without_flow(model: ShipModel) -> float:
    """At rest with no thrust, hard-over rudder must produce (almost) no yaw: no flow, no lift."""
    model.reset()
    h = simulate(model, lambda s: ActuatorCommand(35 * DEG, 0.0, 0.0, 0.0), 120.0)
    return float(np.degrees(np.max(np.abs(h["r"]))))


def munk_double_count_reproduction(U0: float) -> dict:
    """Reproduces the Milestone-2 modelling error: Fossen's full ideal-fluid C_A on top of
    Clarke's captive-test derivatives counts the Munk moment twice."""
    out = {}
    for form in ("mmg", "full_ideal_fluid"):
        m = ShipModel(dt=0.1, added_mass_coriolis=form)
        try:
            z = zigzag(m, U0, 10.0)
            out[form] = z["first_overshoot_deg"]
        except Exception as e:               # an unstable model may leave the valid range
            out[form] = f"diverged: {e}"
    return out


def integrator_comparison(U0: float) -> dict:
    """Same 35-deg turn with Euler and RK4 at dt = 0.5 s versus a fine RK4 reference."""
    out = {}
    for label, dt, method in (("RK4 dt=0.01 (reference)", 0.01, "rk4"),
                              ("RK4 dt=0.5", 0.5, "rk4"),
                              ("Euler dt=0.5", 0.5, "euler")):
        m = ShipModel(dt=dt, integrator=method)
        act = ActuatorState(35 * DEG, m.vessel.max_thrust_ahead, 0.0)
        m.reset(nu=[U0, 0, 0], actuators=act)
        out[label] = simulate(m, lambda s: ActuatorCommand(act.rudder, act.thrust, 0.0), 300.0)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = ShipModel(dt=0.1)
    L = model.vessel.length
    U0 = approach_speed(model)
    print(f"Approach (full-ahead) speed: {U0:.2f} m/s = {U0 / 0.5144:.1f} kn,  L/V = {L / U0:.1f} s")

    tc = turning_circle(model, U0)
    it = initial_turning(model, U0)
    z10 = zigzag(model, U0, 10.0)
    z20 = zigzag(model, U0, 20.0)
    cs = crash_stop(model, U0)
    ls = low_speed_stop(model)

    LV = L / U0
    lim_first = 10.0 if LV < 10 else 20.0 if LV >= 30 else 5.0 + 0.5 * LV
    lim_second = 25.0 if LV < 10 else 40.0 if LV >= 30 else 17.5 + 0.75 * LV
    rows = [
        ("Advance (35 deg)", tc["advance_m"] / L, "L", 4.5),
        ("Tactical diameter (35 deg)", tc["tactical_diameter_m"] / L, "L", 5.0),
        ("Initial turning distance (10 deg)", it / L, "L", 2.5),
        ("10/10 zig-zag 1st overshoot", z10["first_overshoot_deg"], "deg", lim_first),
        ("10/10 zig-zag 2nd overshoot", z10["second_overshoot_deg"], "deg", lim_second),
        ("20/20 zig-zag 1st overshoot", z20["first_overshoot_deg"], "deg", 25.0),
        ("Crash-stop track reach", cs["track_reach_m"] / L, "L", 15.0),
    ]
    print(f"\n{'Manoeuvre':<36s}{'Simulated':>10s}{'IMO limit':>11s}  Within?")
    summary = {"approach_speed_ms": U0, "L_over_V_s": LV, "trials": []}
    for name, val, unit, lim in rows:
        ok = val <= lim
        print(f"{name:<36s}{val:>8.2f} {unit:<3s}{lim:>8.2f} {unit:<3s} {'yes' if ok else 'NO'}")
        summary["trials"].append({"name": name, "value": val, "unit": unit, "imo_limit": lim, "within": ok})
    print(f"\nSteady turning diameter: {tc['steady_turning_diameter_m'] / L:.2f} L, "
          f"speed in steady turn: {tc['steady_speed_ms']:.2f} m/s ({100 * tc['steady_speed_ms'] / U0:.0f} % of approach)")
    print(f"Crash stop time: {cs['time_to_stop_s']:.0f} s")
    print(f"Low-speed stop (4 kn, full astern): {ls['distance_m']:.0f} m = {ls['distance_m'] / L:.2f} L "
          f"in {ls['time_s']:.0f} s")
    summary.update(low_speed_stop_distance_m=ls["distance_m"], low_speed_stop_time_s=ls["time_s"])
    summary.update(steady_turning_diameter_m=tc["steady_turning_diameter_m"])
    summary.update(steady_turn_speed_ms=tc["steady_speed_ms"], crash_stop_time_s=cs["time_to_stop_s"])
    summary["imo_within_count"] = int(sum(t["within"] for t in summary["trials"]))
    summary["imo_total_count"] = len(summary["trials"])

    lt = lateral_translation(ShipModel(dt=0.1))
    print(f"\nLow-speed lateral translation ({lt['lateral_force_N'] / 1e3:.0f} kN, heading held): terminal sway "
          f"{lt['terminal_sway_sim_ms']:.3f} m/s (analytic cross-flow balance {lt['terminal_sway_analytic_ms']:.3f} m/s), "
          f"20 m in {lt['time_to_translate_20m_s']:.0f} s, heading drift {lt['max_abs_heading_change_deg']:.2f} deg")
    r_noflow = rudder_without_flow(ShipModel(dt=0.1))
    print(f"Rudder hard over, no speed, no thrust: max yaw rate {r_noflow:.2e} deg/s")
    munk = munk_double_count_reproduction(U0)
    print(f"10/10 zig-zag 1st overshoot - MMG form: {munk['mmg']} deg | full ideal-fluid C_A (double-counted Munk): {munk['full_ideal_fluid']}")
    summary["low_speed_checks"] = {k: v for k, v in lt.items() if k != "history"}
    summary["low_speed_checks"]["rudder_no_flow_max_yaw_rate_degs"] = r_noflow
    summary["munk_double_count_zigzag10_first_overshoot_deg"] = munk

    # ------------------------------------------------------------ plots
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))
    h = tc["history"]
    ax[0, 0].plot(h["y"] / L, h["x"] / L)
    ax[0, 0].set(title="Turning circle, 35 deg rudder", xlabel="East y / L", ylabel="North x / L", aspect="equal")
    ax[0, 0].grid(True)
    for z, label in ((z10, "10/10"), (z20, "20/20")):
        hz = z["history"]
        ax[0, 1].plot(hz["t"], np.degrees(hz["psi"]), label=f"heading {label}")
        ax[0, 1].plot(hz["t"], np.degrees(hz["rudder"]), "--", label=f"rudder {label}")
    ax[0, 1].set(title="Zig-zag tests", xlabel="time [s]", ylabel="angle [deg]", xlim=(0, 400))
    ax[0, 1].legend(); ax[0, 1].grid(True)
    hc = cs["history"]
    ax[1, 0].plot(hc["t"], hc["u"], label="surge speed u [m/s]")
    ax[1, 0].plot(hc["t"], hc["thrust"] / 1e4, label="thrust [10 kN]")
    ax[1, 0].set(title="Crash stop (full ahead -> full astern)", xlabel="time [s]")
    ax[1, 0].legend(); ax[1, 0].grid(True)
    ax[1, 1].plot(h["t"], h["u"], label="u [m/s]")
    ax[1, 1].plot(h["t"], h["v"], label="v [m/s]")
    ax[1, 1].plot(h["t"], np.degrees(h["r"]), label="r [deg/s]")
    ax[1, 1].set(title="Velocities in the turning test", xlabel="time [s]")
    ax[1, 1].legend(); ax[1, 1].grid(True)
    fig.suptitle("HV-100 (hypothetical) manoeuvring trials - simulated")
    fig.tight_layout()
    fig.savefig(OUT / "manoeuvres.png", dpi=120)

    comp = integrator_comparison(U0)
    fig2, ax2 = plt.subplots(figsize=(7, 7))
    for label, hh in comp.items():
        ax2.plot(hh["y"] / L, hh["x"] / L, label=label)
    ref = comp["RK4 dt=0.01 (reference)"]
    for label in ("RK4 dt=0.5", "Euler dt=0.5"):
        err = math.hypot(comp[label]["x"][-1] - ref["x"][-1], comp[label]["y"][-1] - ref["y"][-1])
        print(f"Final position error after 300 s, {label:<14s}: {err:8.4f} m")
        summary[f"integrator_error_m_{label.replace(' ', '_')}"] = err
    ax2.set(title="Integrator comparison, 35 deg turn", xlabel="East y / L", ylabel="North x / L", aspect="equal")
    ax2.legend(); ax2.grid(True)
    fig2.tight_layout()
    fig2.savefig(OUT / "integrator_comparison.png", dpi=120)

    (OUT / "manoeuvre_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved plots and summary to {OUT}")


if __name__ == "__main__":
    main()
