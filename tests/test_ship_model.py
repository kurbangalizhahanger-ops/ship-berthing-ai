"""
tests/test_ship_model.py

Basic validation tests for the 3-DOF ship model (Milestone 2).
Run from the repository root:   python -m pytest -v
"""

import math

import numpy as np
import pytest

from simulation.parameters import (
    FluidParameters,
    VesselParameters,
    compute_derived,
    default_parameters,
)
from simulation.ship_model import (
    ActuatorCommand,
    ActuatorState,
    ShipModel,
    SimulationError,
    rotation_matrix,
    simulate,
    wrap_angle,
)

DEG = math.pi / 180.0


def bisect(f, lo, hi, tol=1e-10):
    """Simple root finder (kept dependency-free on purpose)."""
    flo = f(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- geometry
def test_wrap_angle():
    assert wrap_angle(0.0) == pytest.approx(0.0)
    assert wrap_angle(3 * math.pi) == pytest.approx(math.pi)
    assert wrap_angle(-math.pi) == pytest.approx(math.pi)          # (-pi, pi]
    assert wrap_angle(2 * math.pi + 0.1) == pytest.approx(0.1)
    assert wrap_angle(-0.1) == pytest.approx(-0.1)


def test_rotation_matrix_is_proper_rotation():
    for psi in np.linspace(-4, 4, 17):
        R = rotation_matrix(psi)
        assert np.allclose(R.T @ R, np.eye(3))
        assert np.linalg.det(R) == pytest.approx(1.0)


def test_rotation_matrix_ned_convention():
    # Heading 0 (bow North): surge moves the ship North (+x)
    assert np.allclose(rotation_matrix(0.0) @ [1, 0, 0], [1, 0, 0])
    # Heading 90 deg (bow East): surge moves the ship East (+y)
    assert np.allclose(rotation_matrix(math.pi / 2) @ [1, 0, 0], [0, 1, 0])
    # Heading 0: positive sway (to starboard) moves the ship East
    assert np.allclose(rotation_matrix(0.0) @ [0, 1, 0], [0, 1, 0])


# -------------------------------------------------------------- parameters
def test_mass_matrix_symmetric_positive_definite():
    _, _, d = default_parameters()
    assert np.allclose(d.M, d.M.T)
    assert np.all(np.linalg.eigvalsh(d.M) > 0)
    assert d.X_udot < 0 and d.Y_vdot < 0 and d.N_rdot < 0       # Fossen sign convention


def test_derived_values_are_plausible():
    _, _, d = default_parameters()
    assert d.mass == pytest.approx(1025 * 0.7 * 100 * 16 * 6)
    assert 0.02 < -d.X_udot / d.mass < 0.15      # surge added mass: a few % of m
    assert 0.5 < -d.Y_vdot / d.mass < 1.5        # sway added mass: order of m
    assert 0.3 < -d.N_rdot / d.Iz < 1.5


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        compute_derived(VesselParameters(length=-1.0), FluidParameters())
    with pytest.raises(ValueError):
        compute_derived(VesselParameters(block_coefficient=1.2), FluidParameters())


# ------------------------------------------------------- matrix properties
@pytest.fixture
def model():
    return ShipModel(dt=0.1)


def test_rigid_body_coriolis_does_no_work(model):
    """Rigid-body Coriolis/centripetal forces are skew-symmetric: nu^T C_RB(nu) nu = 0."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        nu = rng.normal(size=3) * [3.0, 1.0, 0.02]
        assert nu @ model.coriolis_rigid_body(nu) == pytest.approx(0.0, abs=1e-6)


def test_added_mass_coriolis_has_mmg_structure(model):
    """MMG form: surge -m_y v r, sway +m_x u r, no yaw term (Munk moment is inside N_v')."""
    p = model.p
    u, v, r = 4.0, -0.3, 0.01
    c = model.coriolis_added_mass(np.array([u, v, r]))
    assert c[0] == pytest.approx(p.Y_vdot * v * r)
    assert c[1] == pytest.approx(-p.X_udot * u * r)
    assert c[2] == 0.0


def test_damping_is_dissipative(model):
    """nu^T d(nu) > 0 for any non-zero velocity: water always removes energy."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        nu = rng.normal(size=3) * [3.0, 1.0, 0.02]
        assert nu @ model.damping(nu) > 0.0


def test_crossflow_strip_integral_matches_closed_form(model):
    p = model.p
    # pure sway: exact
    v = 0.7
    d = model.damping(np.array([0.0, v, 0.0]))
    expected_Y = -p.Y_vv * v * abs(v) + p.numerical_damping[1, 1] * v
    assert d[1] == pytest.approx(expected_Y, rel=1e-9)
    # pure yaw: midpoint rule vs analytical rho T Cd L^4 / 64
    r = 0.02
    d = model.damping(np.array([0.0, 0.0, r]))
    expected_N = -p.N_rr * r * abs(r) + p.numerical_damping[2, 2] * r
    assert d[2] == pytest.approx(expected_N, rel=2e-3)


# ---------------------------------------------------------------- dynamics
def test_rest_is_equilibrium(model):
    h = simulate(model, lambda s: ActuatorCommand(), 100.0)
    assert np.allclose([h["x"][-1], h["y"][-1], h["psi"][-1]], 0.0)
    assert np.allclose([h["u"][-1], h["v"][-1], h["r"][-1]], 0.0)


def test_free_decay_energy_monotonic(model):
    """With no actuators and no current, kinetic energy should not increase.

    Note: with the MMG added-mass terms the Coriolis part is no longer exactly
    energy-neutral (the Munk-type exchange is hidden inside N_v'), so this is
    checked for a representative coasting case, not proven for every state.
    Ships coast a long way: friction alone removes only ~1/2 of the energy in 300 s."""
    model.reset(nu=[3.0, 0.5, 0.01])
    energies = [model.kinetic_energy()]
    for _ in range(3000):
        model.step(ActuatorCommand())
        energies.append(model.kinetic_energy())
    assert np.all(np.diff(energies) <= 1e-9 * energies[0])
    assert energies[-1] < 0.75 * energies[0]


def test_straight_line_has_no_sway_or_yaw(model):
    h = simulate(model, lambda s: ActuatorCommand(0.0, 60e3, 0.0), 300.0)
    assert np.allclose(h["v"], 0.0) and np.allclose(h["r"], 0.0) and np.allclose(h["y"], 0.0)
    assert h["u"][-1] > 0


def test_steady_speed_matches_force_balance():
    """Constant thrust -> terminal speed where thrust = resistance (solved independently)."""
    m = ShipModel(dt=0.5)
    T = 80e3
    rho, S = m.fluid.rho_water, m.p.wetted_surface
    u_ss = bisect(lambda u: T - 0.5 * rho * S * m.surge_resistance_coefficient(u) * u * u, 0.1, 15.0)
    m.reset(nu=[u_ss * 0.9, 0, 0], actuators=ActuatorState(0.0, T, 0.0))
    h = simulate(m, lambda s: ActuatorCommand(0.0, T, 0.0), 4000.0)
    assert h["u"][-1] == pytest.approx(u_ss, rel=1e-3)


def test_positive_rudder_turns_to_starboard(model):
    model.reset(nu=[5.0, 0, 0], actuators=ActuatorState(0, 80e3, 0))
    h = simulate(model, lambda s: ActuatorCommand(20 * DEG, 80e3, 0), 120.0)
    assert h["r"][-1] > 0
    assert h["psi"][-1] > 0
    assert h["y"][-1] > 0           # started heading North, turned toward East


def test_port_starboard_symmetry():
    a, b = ShipModel(), ShipModel()
    for m in (a, b):
        m.reset(nu=[5.0, 0, 0], actuators=ActuatorState(0, 80e3, 0))
    ha = simulate(a, lambda s: ActuatorCommand(+20 * DEG, 80e3, 0), 200.0)
    hb = simulate(b, lambda s: ActuatorCommand(-20 * DEG, 80e3, 0), 200.0)
    assert np.allclose(ha["x"], hb["x"], atol=1e-8)
    assert np.allclose(ha["y"], -hb["y"], atol=1e-8)
    assert np.allclose(ha["psi"], -hb["psi"], atol=1e-10)


def test_bow_thruster_at_rest(model):
    h = simulate(model, lambda s: ActuatorCommand(0, 0, 50e3), 60.0)
    assert h["r"][-1] > 0           # bow pushed to starboard -> clockwise yaw
    assert h["v"][-1] > 0


# ----------------------------------------------------------------- current
def test_moving_with_the_current_feels_no_force():
    m = ShipModel()
    psi = 30 * DEG
    current = np.array([0.3, 0.4])                    # m/s North, East
    nu_c = rotation_matrix(psi).T @ np.array([*current, 0.0])
    m.reset(eta=[0, 0, psi], nu=nu_c)
    h = simulate(m, lambda s: ActuatorCommand(), 100.0, current_ne=current)
    assert np.allclose([h["u"][-1], h["v"][-1], h["r"][-1]], nu_c, atol=1e-9)
    assert h["x"][-1] == pytest.approx(0.3 * 100.0, rel=1e-6)
    assert h["y"][-1] == pytest.approx(0.4 * 100.0, rel=1e-6)


def test_current_is_galilean_consistent():
    """A uniform current must not change the motion RELATIVE TO THE WATER.
    Heading and yaw rate must be identical; position differs by V_c * t."""
    current = np.array([0.0, 0.5])
    still, drift = ShipModel(), ShipModel()
    nu_r0 = np.array([4.0, 0.0, 0.0])
    still.reset(nu=nu_r0, actuators=ActuatorState(0, 80e3, 0))
    drift.reset(nu=nu_r0 + np.array([0.0, 0.5, 0.0]), actuators=ActuatorState(0, 80e3, 0))  # psi=0: East = +v
    cmd = lambda s: ActuatorCommand(25 * DEG, 80e3, 0)
    hs = simulate(still, cmd, 200.0)
    hd = simulate(drift, cmd, 200.0, current_ne=current)
    assert np.allclose(hs["psi"], hd["psi"], atol=1e-9)
    assert np.allclose(hs["r"], hd["r"], atol=1e-11)
    assert np.allclose(hd["y"] - hs["y"], 0.5 * hs["t"], atol=1e-6)
    assert np.allclose(hd["x"], hs["x"], atol=1e-6)


def test_ship_at_rest_is_carried_by_current():
    m = ShipModel(dt=0.5)
    h = simulate(m, lambda s: ActuatorCommand(), 1500.0, current_ne=np.array([0.0, 0.5]))
    east_speed = h["v"][-1]           # psi stays ~0, so sway = East velocity
    assert 0.3 < east_speed <= 0.5 + 1e-9
    assert h["y"][-1] > 0


# --------------------------------------------------------------- actuators
def test_rudder_rate_limit_and_saturation(model):
    model.step(ActuatorCommand(rudder=90 * DEG))
    assert model.actuators.rudder == pytest.approx(model.p.max_rudder_rate * model.dt)
    for _ in range(50):                               # 5 s
        model.step(ActuatorCommand(rudder=90 * DEG))
    assert model.actuators.rudder == pytest.approx(51 * model.p.max_rudder_rate * model.dt)
    for _ in range(300):
        model.step(ActuatorCommand(rudder=90 * DEG))
    assert model.actuators.rudder == pytest.approx(35 * DEG)


def test_thrust_saturation(model):
    for _ in range(400):
        model.step(ActuatorCommand(thrust=1e9))
    assert model.actuators.thrust == pytest.approx(model.vessel.max_thrust_ahead)
    for _ in range(800):
        model.step(ActuatorCommand(thrust=-1e9))
    assert model.actuators.thrust == pytest.approx(-model.vessel.max_thrust_astern)


def test_non_finite_command_rejected(model):
    with pytest.raises(SimulationError):
        model.step(ActuatorCommand(rudder=float("nan")))


# ------------------------------------------------------- numerical checks
def test_invalid_states_detected(model):
    with pytest.raises(SimulationError):
        model.reset(nu=[float("nan"), 0, 0])
    with pytest.raises(SimulationError):
        model.reset(nu=[20.0, 0, 0])


def test_deterministic(model):
    def run():
        m = ShipModel()
        m.reset(nu=[5.0, 0.1, 0.0])
        return simulate(m, lambda s: ActuatorCommand(10 * DEG * math.sin(s["t"] / 20), 60e3, 10e3), 300.0)
    a, b = run(), run()
    for k in a:
        assert np.array_equal(a[k], b[k])


def test_rk4_converges_faster_than_euler():
    """Halving dt should cut the error ~2x for Euler (1st order) and ~16x for RK4 (4th order).
    Actuators are held constant so only the integrator is being tested."""
    def final_state(dt, method):
        m = ShipModel(dt=dt, integrator=method)
        act = ActuatorState(30 * DEG, 100e3, 0)
        m.reset(nu=[6.0, 0, 0], actuators=act)
        h = simulate(m, lambda s: ActuatorCommand(act.rudder, act.thrust, 0), 100.0)
        return np.array([h["x"][-1], h["y"][-1]])

    ref = final_state(0.01, "rk4")
    e_euler = [np.linalg.norm(final_state(dt, "euler") - ref) for dt in (0.4, 0.2)]
    e_rk4 = [np.linalg.norm(final_state(dt, "rk4") - ref) for dt in (0.4, 0.2)]
    assert 1.6 < e_euler[0] / e_euler[1] < 2.5
    assert e_rk4[0] / e_rk4[1] > 8.0
    assert e_rk4[1] < 1e-3 * e_euler[1]


def test_bow_thruster_loses_effectiveness_with_speed(model):
    assert model.bow_thruster_effectiveness(0.0) == pytest.approx(1.0)
    assert model.bow_thruster_effectiveness(model.vessel.bow_thruster_half_speed) == pytest.approx(0.5)
    assert model.bow_thruster_effectiveness(5.0) < 0.1
    tau_slow = model.actuator_forces(np.array([0.0, 0, 0]), ActuatorState(0, 0, 50e3))
    tau_fast = model.actuator_forces(np.array([4.0, 0, 0]), ActuatorState(0, 0, 50e3))
    assert abs(tau_fast[1]) < 0.2 * abs(tau_slow[1])


def test_bow_and_stern_thrusters_give_pure_sway(model):
    """Equal moments from both thrusters cancel -> sideways push without turning."""
    p = model.p
    F_b = 30e3
    F_s = -F_b * p.x_bow_thruster / p.x_stern_thruster      # zero net yaw moment
    tau = model.actuator_forces(np.zeros(3), ActuatorState(0, 0, F_b, F_s))
    assert tau[1] == pytest.approx(F_b + F_s)
    assert tau[2] == pytest.approx(0.0, abs=1e-6)
