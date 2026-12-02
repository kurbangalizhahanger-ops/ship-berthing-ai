"""
simulation/disturbances.py

Environmental disturbances: wind, current and a simplified wave force.

DIRECTION CONVENTIONS (the most common source of sign errors!)
    * Wind direction  beta_w  = direction the wind comes FROM (meteorological),
      measured clockwise from North. beta_w = 0 -> "north wind", blows toward South.
    * Current direction beta_c = direction the current flows TOWARD (oceanographic),
      measured clockwise from North. beta_c = 90 deg -> water moves East.
These are the conventions used on real charts and weather reports.

PHYSICAL STATUS
    Wind   : physically modelled with quasi-static drag coefficients (FORM as in the
             simplified wind-coefficient model in Fossen 2021). Coefficient VALUES are assumptions.
    Gusts  : simplified - first-order filtered white noise (Ornstein-Uhlenbeck).
    Current: physically modelled through relative velocity in ship_model.py
             (uniform in space, constant in time).
    Waves  : SIMPLIFIED APPROXIMATION - a periodic force, not a wave-spectrum
             or seakeeping model. Off by default (sheltered harbour).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from simulation.parameters import FluidParameters, VesselParameters

KNOT = 0.514444  # m/s per knot (exact definition: 1852 m / 3600 s)


@dataclass(frozen=True)
class WindageParameters:
    """Above-water geometry and wind coefficients of HV-100 (all [ASSUM])."""
    frontal_area: float = 160.0   # m^2  A_F: beam 16 m x ~10 m (hull freeboard + superstructure)
    lateral_area: float = 600.0   # m^2  A_L: 100 m x 4 m freeboard + 20 m x 10 m superstructure
    c_x: float = 0.70             # -    [ASSUM] order of magnitude for small cargo ships; not from a data set
    c_y: float = 0.85             # -    [ASSUM]
    c_n: float = 0.10             # -    [ASSUM]


@dataclass
class EnvironmentConditions:
    """One environmental scenario. Speeds in m/s, directions in rad."""
    wind_speed: float = 0.0            # m/s, mean speed at 10 m height
    wind_direction: float = 0.0        # rad, coming FROM, clockwise from North
    gust_intensity: float = 0.0        # -, std of gust speed as fraction of mean speed
    gust_time_constant: float = 20.0   # s
    current_speed: float = 0.0         # m/s
    current_direction: float = 0.0     # rad, flowing TOWARD, clockwise from North
    wave_force_amplitude: float = 0.0  # N, amplitude of simplified periodic sway force
    wave_period: float = 8.0           # s
    wave_direction: float = 0.0        # rad, coming FROM

    def to_dict(self) -> dict:
        return {
            "wind_speed_ms": self.wind_speed, "wind_speed_kn": self.wind_speed / KNOT,
            "wind_direction_deg": math.degrees(self.wind_direction),
            "wind_direction_convention": "coming from, clockwise from North",
            "gust_intensity": self.gust_intensity,
            "current_speed_ms": self.current_speed, "current_speed_kn": self.current_speed / KNOT,
            "current_direction_deg": math.degrees(self.current_direction),
            "current_direction_convention": "flowing toward, clockwise from North",
            "wave_force_amplitude_N": self.wave_force_amplitude, "wave_period_s": self.wave_period,
        }


def current_velocity_ne(env: EnvironmentConditions) -> np.ndarray:
    """Current as an earth-fixed (North, East) velocity vector [m/s]."""
    return env.current_speed * np.array([math.cos(env.current_direction), math.sin(env.current_direction)])


def wind_velocity_ne(speed: float, direction_from: float) -> np.ndarray:
    """Air velocity over ground (North, East). Wind FROM North moves air TOWARD South."""
    return -speed * np.array([math.cos(direction_from), math.sin(direction_from)])


def wind_forces(
    nu: np.ndarray,
    psi: float,
    wind_speed: float,
    wind_direction: float,
    windage: WindageParameters,
    vessel: VesselParameters,
    fluid: FluidParameters,
) -> np.ndarray:
    """Wind force/moment [X, Y, N] in body axes.

    Apparent (relative) wind = air velocity - ship velocity, both over ground.
    gamma = angle the apparent wind comes FROM, relative to the bow
            (0 = head wind, +90 deg = from starboard).
        X = -1/2 rho_a V^2 c_x cos(gamma) A_F       head wind pushes the ship astern
        Y = -1/2 rho_a V^2 c_y sin(gamma) A_L       wind from starboard pushes to port
        N = -1/2 rho_a V^2 c_n sin(2 gamma) A_L L   bow-quarter wind turns the bow away
    """
    if wind_speed <= 0.0:
        return np.zeros(3)
    c, s = math.cos(psi), math.sin(psi)
    w_ne = wind_velocity_ne(wind_speed, wind_direction)
    w_body = np.array([c * w_ne[0] + s * w_ne[1], -s * w_ne[0] + c * w_ne[1]])  # R^T
    app = w_body - nu[:2]                     # apparent air velocity seen from the ship
    V2 = float(app @ app)
    if V2 < 1e-12:
        return np.zeros(3)
    gamma = math.atan2(-app[1], -app[0])      # direction it comes FROM (opposite of flow)
    q = 0.5 * fluid.rho_air * V2
    return np.array([
        -q * windage.c_x * math.cos(gamma) * windage.frontal_area,
        -q * windage.c_y * math.sin(gamma) * windage.lateral_area,
        -q * windage.c_n * math.sin(2.0 * gamma) * windage.lateral_area * vessel.length,
    ])


def wave_forces(t: float, psi: float, env: EnvironmentConditions, vessel: VesselParameters,
                phase: float = 0.0) -> np.ndarray:
    """SIMPLIFIED periodic wave force. Not a hydrodynamic wave model.

    The force amplitude is projected onto the hull by the relative wave angle
    (beam seas -> mostly sway, head seas -> mostly surge) with a small yaw
    moment. It has zero mean, so it causes oscillation but no drift.
    """
    if env.wave_force_amplitude <= 0.0:
        return np.zeros(3)
    rel = env.wave_direction - psi
    a = env.wave_force_amplitude * math.sin(2.0 * math.pi * t / env.wave_period + phase)
    return np.array([
        -a * math.cos(rel),
        -a * math.sin(rel),
        -0.05 * vessel.length * a * math.sin(2.0 * rel),   # 0.05 L lever arm [ASSUM]
    ])


@dataclass
class DisturbanceModel:
    """Time-varying disturbances for one episode. Deterministic for a given seed."""
    env: EnvironmentConditions
    vessel: VesselParameters
    fluid: FluidParameters
    windage: WindageParameters = field(default_factory=WindageParameters)
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.gust = 0.0                                   # m/s, gust speed deviation
        self.wave_phase = float(self.rng.uniform(0, 2 * math.pi))
        self.t = 0.0

    def advance(self, dt: float) -> None:
        """Advance gust state (exact discretisation of an Ornstein-Uhlenbeck process)."""
        self.t += dt
        sigma = self.env.gust_intensity * self.env.wind_speed
        if sigma > 0.0:
            a = math.exp(-dt / self.env.gust_time_constant)
            self.gust = a * self.gust + sigma * math.sqrt(1.0 - a * a) * float(self.rng.standard_normal())

    @property
    def current_wind_speed(self) -> float:
        return max(0.0, self.env.wind_speed + self.gust)

    def current_ne(self) -> np.ndarray:
        return current_velocity_ne(self.env)

    def external_forces(self, eta: np.ndarray, nu: np.ndarray) -> np.ndarray:
        """Wind + wave forces (current acts through relative velocity, not here)."""
        psi = float(eta[2])
        tau = wind_forces(nu, psi, self.current_wind_speed, self.env.wind_direction,
                          self.windage, self.vessel, self.fluid)
        tau += wave_forces(self.t, psi, self.env, self.vessel, self.wave_phase)
        return tau
