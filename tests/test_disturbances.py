"""tests/test_disturbances.py - direction conventions and sanity of wind/current/wave models."""

import math

import numpy as np
import pytest

from simulation.disturbances import (
    KNOT,
    DisturbanceModel,
    EnvironmentConditions,
    WindageParameters,
    current_velocity_ne,
    wind_forces,
    wind_velocity_ne,
)
from simulation.parameters import FluidParameters, VesselParameters
from simulation.ship_model import ActuatorCommand, ShipModel, simulate

V, F, W = VesselParameters(), FluidParameters(), WindageParameters()
DEG = math.pi / 180


def test_knot_definition():
    assert KNOT == pytest.approx(1852.0 / 3600.0, rel=1e-5)


def test_direction_conventions():
    # Wind FROM North -> air moves South
    assert np.allclose(wind_velocity_ne(10.0, 0.0), [-10.0, 0.0])
    # Current TOWARD East -> water moves East
    env = EnvironmentConditions(current_speed=1.0, current_direction=90 * DEG)
    assert np.allclose(current_velocity_ne(env), [0.0, 1.0])


def test_head_wind_pushes_astern():
    tau = wind_forces(np.zeros(3), 0.0, 10.0, 0.0, W, V, F)   # bow North, wind from North
    assert tau[0] < 0 and abs(tau[1]) < 1e-6 and abs(tau[2]) < 1e-6


def test_beam_wind_from_starboard_pushes_to_port():
    tau = wind_forces(np.zeros(3), 0.0, 10.0, 90 * DEG, W, V, F)  # bow North, wind from East
    assert tau[1] < 0 and abs(tau[0]) < 1e-6
    expected = 0.5 * F.rho_air * 100.0 * W.c_y * W.lateral_area
    assert -tau[1] == pytest.approx(expected)


def test_bow_quarter_wind_turns_bow_away():
    tau = wind_forces(np.zeros(3), 0.0, 10.0, 45 * DEG, W, V, F)  # from starboard bow
    assert tau[2] < 0                                              # bow pushed to port


def test_wind_force_scales_with_speed_squared():
    a = wind_forces(np.zeros(3), 0.0, 5.0, 60 * DEG, W, V, F)
    b = wind_forces(np.zeros(3), 0.0, 10.0, 60 * DEG, W, V, F)
    assert np.allclose(b, 4.0 * a)


def test_apparent_wind_includes_ship_motion():
    # Ship moving North at 5 m/s in calm air feels a 5 m/s head wind
    tau_moving = wind_forces(np.array([5.0, 0, 0]), 0.0, 0.0 + 1e-9, 0.0, W, V, F)
    tau_static = wind_forces(np.zeros(3), 0.0, 5.0, 0.0, W, V, F)
    assert tau_moving[0] == pytest.approx(tau_static[0], rel=1e-6)


def test_wind_drifts_ship_downwind():
    env = EnvironmentConditions(wind_speed=15 * KNOT, wind_direction=270 * DEG)  # from West
    dist = DisturbanceModel(env, V, F, seed=0)
    m = ShipModel(dt=0.25)
    for _ in range(int(300 / 0.25)):
        tau = dist.external_forces(m.eta, m.nu)
        m.step(ActuatorCommand(), dist.current_ne(), tau)
        dist.advance(m.dt)
    assert m.eta[1] > 5.0                                          # pushed East


def test_gusts_deterministic_with_seed_and_bounded_variance():
    env = EnvironmentConditions(wind_speed=10.0, gust_intensity=0.15)
    a = DisturbanceModel(env, V, F, seed=42)
    b = DisturbanceModel(env, V, F, seed=42)
    sa, sb = [], []
    for _ in range(20000):
        a.advance(0.5); b.advance(0.5)
        sa.append(a.gust); sb.append(b.gust)
    assert sa == sb
    assert np.std(sa) == pytest.approx(1.5, rel=0.2)               # sigma = 0.15 * 10


def test_wave_force_zero_mean():
    env = EnvironmentConditions(wave_force_amplitude=20e3, wave_period=8.0, wave_direction=90 * DEG)
    d = DisturbanceModel(env, V, F, seed=1)
    forces = []
    for _ in range(int(80 / 0.1)):
        forces.append(d.external_forces(np.zeros(3), np.zeros(3)))
        d.advance(0.1)
    forces = np.array(forces)
    assert abs(forces[:, 1].mean()) < 0.02 * 20e3
    assert forces[:, 1].max() == pytest.approx(20e3, rel=0.02)
