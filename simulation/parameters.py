"""
simulation/parameters.py

Vessel, fluid and actuator parameters for the 3-DOF manoeuvring model.

THE SIMULATED SHIP IS HYPOTHETICAL.
"HV-100" is not a real vessel. Its main dimensions were chosen to resemble a
small general-cargo / feeder ship so that the numbers are plausible, but no
value below is a measurement of a real ship.

Every parameter carries a SOURCE TAG:

    [PUB]   value or formula taken from a published reference (listed below)
    [SPEC]  publicly available vessel specification          (none used here)
    [ASSUM] assumed for an illustrative model
    [NUM]   selected for numerical stability / robustness

References (formulas only; check the original before quoting in a report):
    R1  Fossen, T. I. (2021). Handbook of Marine Craft Hydrodynamics and
        Motion Control, 2nd ed. Wiley.
    R2  Clarke, D., Gedling, P. & Hine, G. (1983). The application of
        manoeuvring criteria in hull design using linear theory.
        Transactions of RINA, 125, 45-68.
    R3  Yasukawa, H. & Yoshimura, Y. (2015). Introduction of MMG standard
        method for ship maneuvering predictions. Journal of Marine Science
        and Technology, 20(1), 37-52.
    R4  ITTC (1957) model-ship correlation line, C_F = 0.075/(log10 Re - 2)^2.
    R5  Molland, A. F., Turnock, S. R. & Hudson, D. A. (2017). Ship Resistance
        and Propulsion, 2nd ed. Cambridge University Press
        (Denny-Mumford wetted-surface approximation S = 1.7 L T + V/T).
    R6  SOLAS Chapter II-1, Regulation 29 (steering gear: 35 deg one side to
        30 deg other side in <= 28 s).
    R7  Hoerner, S. F. (1965). Fluid-Dynamic Drag (cross-flow drag data).
    R8  Molland, A. F. & Turnock, S. R. (2007). Marine Rudders and Control
        Surfaces. Butterworth-Heinemann (rudder-area guidance).

Units: SI everywhere (m, s, kg, N, N*m, rad). Degrees appear only in names
ending in "_deg" and are converted immediately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# Fluid properties
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FluidParameters:
    rho_water: float = 1025.0        # kg/m^3  [PUB] typical sea water density
    nu_water: float = 1.19e-6        # m^2/s   [PUB] kinematic viscosity, sea water ~15 degC (ITTC tables)
    rho_air: float = 1.225           # kg/m^3  [PUB] ISA sea-level air density (used by the wind model)
    g: float = 9.81                  # m/s^2   [PUB]


# --------------------------------------------------------------------------
# Vessel parameters (primary inputs)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class VesselParameters:
    name: str = "HV-100 (hypothetical feeder vessel)"

    # --- Main dimensions --------------------------------------------------
    length: float = 100.0            # m   L_pp            [ASSUM]
    beam: float = 16.0               # m   B               [ASSUM]
    draft: float = 6.0               # m   T               [ASSUM]
    block_coefficient: float = 0.70  # -   C_B             [ASSUM] typical for general cargo
    radius_of_gyration_ratio: float = 0.25  # -  k_zz / L  [ASSUM] common rule of thumb for merchant ships (0.25 L is also the value used for KVLCC2 benchmark data)

    # --- Resistance & damping --------------------------------------------
    form_factor: float = 1.20        # -   (1+k) on ITTC-57 friction        [ASSUM] typical full-form range 1.1-1.3
    crossflow_drag_coefficient: float = 0.80  # - 2-D sectional C_d       [ASSUM] order of magnitude of 2-D cross-flow drag data for blunt sections in deep water (cf. R7); not read from a specific curve
    # Very small linear damping in sway and yaw, active even at zero speed, so
    # these modes never become completely undamped (quadratic terms vanish at
    # rest). 1e-4 1/s = e-folding time ~ 2.8 h: far too weak to affect
    # manoeuvres, but it guarantees exponential decay of tiny velocities.
    # Surge is excluded: its ITTC friction term already acts at low speed.
    numerical_linear_damping_ratio: float = 1.0e-4  # 1/s, fraction of (m + added mass)  [NUM]

    # --- Main propeller (single, fixed-pitch, modelled as thrust force) ---
    propeller_diameter: float = 3.6  # m   ~0.6 T                           [ASSUM]
    max_thrust_ahead: float = 120.0e3   # N                                 [ASSUM] gives ~14 kn top speed in this resistance model
    max_thrust_astern: float = 72.0e3   # N  (magnitude) 60 % of ahead      [ASSUM] fixed-pitch propellers are weaker astern
    thrust_rate_limit: float = 8.0e3    # N/s  (0 -> full ahead in 15 s)    [ASSUM] engine/propeller response

    # --- Rudder (single, behind propeller) --------------------------------
    rudder_area: float = 10.0        # m^2 [ASSUM] sized with the classification-society rule of thumb A_R ~ T L/100 (1+25 (B/L)^2) = 9.8 m^2, as discussed in R8 (check the original before citing)
    rudder_aspect_ratio: float = 1.6 # -                                    [ASSUM] typical 1.5-2.0
    max_rudder_angle_deg: float = 35.0  # deg                              [PUB] R6 (standard hard-over angle)
    max_rudder_rate_deg: float = 2.32   # deg/s = 65 deg / 28 s            [PUB] R6 (minimum required rate)
    rudder_x_ratio: float = -0.5     # -   rudder position x_R / L (at the stern) [ASSUM]
    # Hull/propeller/rudder interaction factors. Their FORM follows the MMG
    # method (R3); the VALUES are of the same order as those R3 lists for the
    # KVLCC2 tanker, but they are assumptions for HV-100, not measurements.
    wake_fraction: float = 0.25              # w    : inflow speed = (1-w) u       [ASSUM]
    slipstream_factor: float = 0.5           # kappa: share of far-wake speed-up reaching the rudder [ASSUM]
    rudder_flow_straightening: float = 0.5   # gamma_R: fraction of local drift angle seen by rudder [ASSUM]
    rudder_drag_deduction: float = 0.35      # t_R  : X_R = -(1-t_R) F_N sin(delta) [ASSUM]
    rudder_hull_interaction: float = 0.30    # a_H  : extra hull side force from rudder [ASSUM]
    rudder_hull_force_x_ratio: float = -0.45 # x_H / L : where that extra force acts  [ASSUM]

    # --- Bow thruster (tunnel thruster) -----------------------------------
    has_bow_thruster: bool = True
    max_bow_thrust: float = 50.0e3   # N                                    [ASSUM] ~0.5 MW class tunnel thruster
    bow_thrust_rate_limit: float = 10.0e3  # N/s (0 -> full in 5 s)         [ASSUM]
    bow_thruster_x_ratio: float = 0.42     # -  x_BT / L                    [ASSUM]
    # Stern tunnel thruster. Many modern feeders/ferries have one. We include it
    # because a single-screw ship with only a bow thruster cannot move sideways
    # without tugs, and tug assistance is not modelled. Applies to BOTH controllers.
    has_stern_thruster: bool = True
    max_stern_thrust: float = 35.0e3       # N                              [ASSUM]
    stern_thrust_rate_limit: float = 7.0e3 # N/s (0 -> full in 5 s)         [ASSUM]
    stern_thruster_x_ratio: float = -0.42  # -  x_ST / L                    [ASSUM]
    # Tunnel thrusters lose effectiveness as forward speed rises (the jet is bent
    # aft by the passing flow). Qualitative trend is well documented; the shape
    # eta = 1 / (1 + (u / u_half)^2) and u_half are assumptions.
    bow_thruster_half_speed: float = 1.5   # m/s: speed at which effectiveness is 50 %  [ASSUM]

    # --- Clarke (1983) derivatives are scaled with the actual forward speed
    #     |u_r| in ship_model.py, so no fixed reference speed is needed.

    # --- Simulation safety bounds (NOT physical limits; used to detect
    #     a numerically broken state, never to clip velocities) ------------
    max_valid_speed: float = 15.0    # m/s                                  [NUM]
    max_valid_yaw_rate: float = 0.5  # rad/s                                [NUM]


# --------------------------------------------------------------------------
# Derived quantities
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DerivedParameters:
    """Quantities computed from VesselParameters + FluidParameters.

    All hydrodynamic "derivatives" follow the sign convention of R1:
    added-mass derivatives (X_udot, Y_vdot, ...) are NEGATIVE numbers,
    damping derivatives (Y_v', N_r', ...) are mostly NEGATIVE numbers.
    """
    displacement_volume: float       # m^3   nabla = C_B L B T
    mass: float                      # kg    m = rho * nabla
    Iz: float                        # kg m^2  m * (k_zz)^2
    wetted_surface: float            # m^2   Denny-Mumford (R5)

    X_udot: float                    # kg      surge added mass (negative)
    Y_vdot: float                    # kg      sway added mass (negative)
    Y_rdot: float                    # kg m    sway-yaw added mass coupling (negative/small)
    N_vdot: float                    # kg m    (set equal to Y_rdot: symmetric M_A)
    N_rdot: float                    # kg m^2  yaw added inertia (negative)

    # Non-dimensional Clarke linear damping derivatives (prime system)
    Yv_p: float
    Yr_p: float
    Nv_p: float
    Nr_p: float

    # Cross-flow quadratic damping coefficients (dimensional, negative)
    Y_vv: float                      # N / (m/s)^2
    N_rr: float                      # N m / (rad/s)^2

    M: np.ndarray = field(repr=False)        # 3x3 total inertia matrix  M_RB + M_A
    M_RB: np.ndarray = field(repr=False)
    M_A: np.ndarray = field(repr=False)
    M_inv: np.ndarray = field(repr=False)

    propeller_disc_area: float = 0.0  # m^2
    max_rudder_angle: float = 0.0     # rad
    max_rudder_rate: float = 0.0      # rad/s
    x_rudder: float = 0.0             # m
    x_bow_thruster: float = 0.0       # m
    x_stern_thruster: float = 0.0     # m
    numerical_damping: np.ndarray = field(default=None, repr=False)  # 3x3, N/(m/s) etc.


def clarke_coefficients(L: float, B: float, T: float, CB: float) -> dict:
    """Clarke, Gedling & Hine (1983) empirical linear derivatives (R2, as given in R1).

    Returned values are NON-DIMENSIONAL (prime system):
        added mass:  Y_vdot' = Y_vdot / (0.5 rho L^3),  Y_rdot', N_vdot' / (0.5 rho L^4),
                     N_rdot' / (0.5 rho L^5)
        damping:     Y_v'    = Y_v / (0.5 rho L^2 U),   Y_r', N_v' / (0.5 rho L^3 U),
                     N_r'    / (0.5 rho L^4 U)
    """
    S = math.pi * (T / L) ** 2
    return {
        "Yvdot_p": -S * (1.0 + 0.16 * CB * B / T - 5.1 * (B / L) ** 2),
        "Yrdot_p": -S * (0.67 * B / L - 0.0033 * (B / T) ** 2),
        "Nvdot_p": -S * (1.1 * B / L - 0.041 * B / T),
        "Nrdot_p": -S * (1.0 / 12.0 + 0.017 * CB * B / T - 0.33 * B / L),
        "Yv_p": -S * (1.0 + 0.40 * CB * B / T),
        "Yr_p": -S * (-0.5 + 2.2 * B / L - 0.080 * B / T),
        "Nv_p": -S * (0.5 + 2.4 * T / L),
        "Nr_p": -S * (0.25 + 0.039 * B / T - 0.56 * B / L),
    }


def compute_derived(vessel: VesselParameters, fluid: FluidParameters) -> DerivedParameters:
    """Compute mass, inertia, added mass and damping coefficients."""
    _validate(vessel, fluid)
    L, B, T, CB = vessel.length, vessel.beam, vessel.draft, vessel.block_coefficient
    rho = fluid.rho_water

    nabla = CB * L * B * T                                   # m^3
    m = rho * nabla                                          # kg
    Iz = m * (vessel.radius_of_gyration_ratio * L) ** 2      # kg m^2
    S_wet = 1.7 * L * T + nabla / T                          # m^2  (R5)

    c = clarke_coefficients(L, B, T, CB)

    # Surge added mass: Soding (1982) approximation as quoted in R1:
    #   X_udot = -2.7 rho nabla^(5/3) / L^2                   [PUB, via R1]
    X_udot = -2.7 * rho * nabla ** (5.0 / 3.0) / L ** 2
    Y_vdot = c["Yvdot_p"] * 0.5 * rho * L ** 3
    Y_rdot_raw = c["Yrdot_p"] * 0.5 * rho * L ** 4
    N_vdot_raw = c["Nvdot_p"] * 0.5 * rho * L ** 4
    N_rdot = c["Nrdot_p"] * 0.5 * rho * L ** 5
    # Potential-flow added mass is symmetric; Clarke's regression gives slightly
    # different Y_rdot and N_vdot. We use their mean so that M_A = M_A^T,
    # which is needed for the energy (passivity) properties of the model. [NUM]
    Y_rdot = N_vdot = 0.5 * (Y_rdot_raw + N_vdot_raw)

    M_RB = np.diag([m, m, Iz])                               # CG at origin (x_g = 0) [ASSUM]
    M_A = -np.array([[X_udot, 0.0, 0.0],
                     [0.0, Y_vdot, Y_rdot],
                     [0.0, N_vdot, N_rdot]])
    M = M_RB + M_A

    # Cross-flow drag, integrated along a box-shaped hull of length L, draft T:
    #   Y = -0.5 rho T C_d L v|v|
    #   N = -int_{-L/2}^{L/2} 0.5 rho T C_d |x r| (x r) x dx = -(rho T C_d L^4 / 64) r|r|
    Cd = vessel.crossflow_drag_coefficient
    Y_vv = -0.5 * rho * T * Cd * L
    N_rr = -rho * T * Cd * L ** 4 / 64.0

    numerical_damping = vessel.numerical_linear_damping_ratio * np.diag([0.0, M[1, 1], M[2, 2]])

    return DerivedParameters(
        displacement_volume=nabla, mass=m, Iz=Iz, wetted_surface=S_wet,
        X_udot=X_udot, Y_vdot=Y_vdot, Y_rdot=Y_rdot, N_vdot=N_vdot, N_rdot=N_rdot,
        Yv_p=c["Yv_p"], Yr_p=c["Yr_p"], Nv_p=c["Nv_p"], Nr_p=c["Nr_p"],
        Y_vv=Y_vv, N_rr=N_rr,
        M=M, M_RB=M_RB, M_A=M_A, M_inv=np.linalg.inv(M),
        propeller_disc_area=math.pi * vessel.propeller_diameter ** 2 / 4.0,
        max_rudder_angle=math.radians(vessel.max_rudder_angle_deg),
        max_rudder_rate=math.radians(vessel.max_rudder_rate_deg),
        x_rudder=vessel.rudder_x_ratio * L,
        x_bow_thruster=vessel.bow_thruster_x_ratio * L,
        x_stern_thruster=vessel.stern_thruster_x_ratio * L,
        numerical_damping=numerical_damping,
    )


def _validate(v: VesselParameters, f: FluidParameters) -> None:
    """Reject physically meaningless inputs early, with a clear message."""
    positive = {
        "length": v.length, "beam": v.beam, "draft": v.draft,
        "block_coefficient": v.block_coefficient, "rho_water": f.rho_water,
        "nu_water": f.nu_water, "propeller_diameter": v.propeller_diameter,
        "rudder_area": v.rudder_area, "rudder_aspect_ratio": v.rudder_aspect_ratio,
        "max_thrust_ahead": v.max_thrust_ahead, "max_thrust_astern": v.max_thrust_astern,
        "thrust_rate_limit": v.thrust_rate_limit, "max_rudder_rate_deg": v.max_rudder_rate_deg,
    }
    for name, value in positive.items():
        if not (value > 0.0 and math.isfinite(value)):
            raise ValueError(f"Parameter '{name}' must be positive and finite, got {value}")
    if not 0.3 <= v.block_coefficient <= 0.9:
        raise ValueError("block_coefficient outside the plausible range 0.3-0.9")
    if not 0.0 < v.max_rudder_angle_deg <= 45.0:
        raise ValueError("max_rudder_angle_deg must be in (0, 45]")
    if v.beam >= v.length or v.draft >= v.beam:
        raise ValueError("Expected L > B > T for a conventional displacement hull")


def default_parameters() -> tuple[VesselParameters, FluidParameters, DerivedParameters]:
    """Convenience: the standard HV-100 vessel in sea water."""
    vessel, fluid = VesselParameters(), FluidParameters()
    return vessel, fluid, compute_derived(vessel, fluid)


def parameter_table() -> str:
    """Human-readable summary (useful for the report and for sanity checks)."""
    v, f, d = default_parameters()
    rows = [
        ("Length L_pp", v.length, "m"), ("Beam B", v.beam, "m"), ("Draft T", v.draft, "m"),
        ("Block coefficient C_B", v.block_coefficient, "-"),
        ("Displacement volume", d.displacement_volume, "m^3"), ("Mass m", d.mass, "kg"),
        ("Yaw inertia I_z", d.Iz, "kg m^2"), ("Wetted surface S", d.wetted_surface, "m^2"),
        ("X_udot", d.X_udot, "kg"), ("Y_vdot", d.Y_vdot, "kg"),
        ("Y_rdot = N_vdot", d.Y_rdot, "kg m"), ("N_rdot", d.N_rdot, "kg m^2"),
        ("Y_v'", d.Yv_p, "-"), ("Y_r'", d.Yr_p, "-"), ("N_v'", d.Nv_p, "-"), ("N_r'", d.Nr_p, "-"),
        ("Y_|v|v (cross-flow)", d.Y_vv, "N s^2/m^2"), ("N_|r|r (cross-flow)", d.N_rr, "N m s^2"),
        ("Max thrust ahead", v.max_thrust_ahead, "N"), ("Max thrust astern", v.max_thrust_astern, "N"),
        ("Max rudder angle", v.max_rudder_angle_deg, "deg"), ("Max rudder rate", v.max_rudder_rate_deg, "deg/s"),
        ("Max bow thrust", v.max_bow_thrust, "N"),
        ("Max stern thrust", v.max_stern_thrust, "N"),
    ]
    return "\n".join(f"{name:<26s} {value:>14.5g}  {unit}" for name, value, unit in rows)


if __name__ == "__main__":
    print(parameter_table())
