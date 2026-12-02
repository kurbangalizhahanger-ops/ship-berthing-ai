"""
simulation/ship_model.py

3-DOF (surge, sway, yaw) horizontal-plane manoeuvring model of the
hypothetical vessel HV-100, written in Fossen's vectorial form (R1):

    eta_dot = R(psi) nu
    M_RB nu_dot + C_RB(nu) nu + M_A nu_r_dot + C_A(nu_r) nu_r + D(nu_r) nu_r
        = tau_actuators + tau_external

with C_A in the reduced MMG form (R3) because the Clarke damping derivatives
already contain the ideal-fluid Munk moment (see coriolis_added_mass()).

    eta  = [x, y, psi]  earth-fixed (NED): x North [m], y East [m], psi heading [rad]
    nu   = [u, v, r]    body-fixed velocities OVER GROUND: u surge [m/s] (forward +),
                        v sway [m/s] (starboard +), r yaw rate [rad/s] (clockwise seen from above +)
    nu_r = nu - nu_c    velocity RELATIVE TO THE WATER (nu_c = current in body axes)

Hydrodynamic forces (added mass, Coriolis of added mass, damping) depend on
the velocity relative to the water; rigid-body inertia depends on the
velocity relative to the ground (Newton's 2nd law holds in the earth frame).

Sign conventions (full derivation in docs/model_derivation.md):
    * psi = 0 -> bow points North; psi = +90 deg -> bow points East.
    * Positive rudder angle delta (trailing edge to starboard) -> ship turns to STARBOARD (r > 0).
    * Positive thrust -> ahead. Positive bow / stern thrust -> pushes that end to starboard.

Wind and waves are NOT computed here (see simulation/disturbances.py). They enter through the
generic `tau_external` argument. Current enters through `current_ne`
because it changes the relative velocity, not just the force.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from simulation.parameters import (
    DerivedParameters,
    FluidParameters,
    VesselParameters,
    compute_derived,
)


class SimulationError(RuntimeError):
    """Raised when the simulated state becomes non-finite or physically implausible."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def wrap_angle(angle: float) -> float:
    """Wrap an angle to the interval (-pi, pi]."""
    a = math.fmod(angle + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi


def rotation_matrix(psi: float) -> np.ndarray:
    """R(psi): rotates a body-fixed vector [u, v, r] into earth-fixed [x_dot, y_dot, psi_dot]."""
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]])


@dataclass
class ActuatorState:
    """Actual actuator positions (what the hardware is doing right now)."""
    rudder: float = 0.0        # rad
    thrust: float = 0.0        # N
    bow_thrust: float = 0.0    # N
    stern_thrust: float = 0.0  # N

    def as_array(self) -> np.ndarray:
        return np.array([self.rudder, self.thrust, self.bow_thrust, self.stern_thrust])


@dataclass
class ActuatorCommand:
    """Requested actuator set-points (what the controller asks for)."""
    rudder: float = 0.0        # rad
    thrust: float = 0.0        # N
    bow_thrust: float = 0.0    # N
    stern_thrust: float = 0.0  # N


# --------------------------------------------------------------------------
# The ship model
# --------------------------------------------------------------------------
class ShipModel:
    """Deterministic 3-DOF ship simulator with actuator saturation and rate limits."""

    def __init__(
        self,
        vessel: Optional[VesselParameters] = None,
        fluid: Optional[FluidParameters] = None,
        dt: float = 0.1,
        integrator: str = "rk4",
        added_mass_coriolis: str = "mmg",
    ) -> None:
        if not (0.0 < dt <= 1.0):
            raise ValueError("dt must be in (0, 1] s for this model")
        if integrator not in ("rk4", "euler"):
            raise ValueError("integrator must be 'rk4' or 'euler'")
        # "mmg" (used everywhere) or "full_ideal_fluid" (Fossen's complete C_A).
        # The second option exists ONLY to reproduce the double-counting error found in
        # Milestone 2 (it adds the Munk moment a second time); see the regression test.
        if added_mass_coriolis not in ("mmg", "full_ideal_fluid"):
            raise ValueError("added_mass_coriolis must be 'mmg' or 'full_ideal_fluid'")
        self.added_mass_coriolis = added_mass_coriolis
        self.vessel = vessel or VesselParameters()
        self.fluid = fluid or FluidParameters()
        self.p: DerivedParameters = compute_derived(self.vessel, self.fluid)
        self.dt = dt
        self.integrator = integrator
        # Rudder lift slope (Fujii's formula as used in the MMG method, R3)  [PUB]
        lam = self.vessel.rudder_aspect_ratio
        self.rudder_lift_slope = 6.13 * lam / (lam + 2.25)   # 1/rad
        # Strip positions for the cross-flow drag integral (midpoint rule)
        n_strips = 40                                          # [NUM] converged to <0.1 %
        L = self.vessel.length
        dx = L / n_strips
        self._strip_x = -L / 2 + dx * (np.arange(n_strips) + 0.5)
        self._strip_coef = (0.5 * self.fluid.rho_water * self.vessel.draft
                            * self.vessel.crossflow_drag_coefficient * dx)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(
        self,
        eta: Optional[np.ndarray] = None,
        nu: Optional[np.ndarray] = None,
        actuators: Optional[ActuatorState] = None,
    ) -> None:
        self.eta = np.zeros(3) if eta is None else np.asarray(eta, dtype=float).copy()
        self.nu = np.zeros(3) if nu is None else np.asarray(nu, dtype=float).copy()
        if self.eta.shape != (3,) or self.nu.shape != (3,):
            raise ValueError("eta and nu must have shape (3,)")
        self.eta[2] = wrap_angle(self.eta[2])
        self.actuators = actuators or ActuatorState()
        self.time = 0.0
        self._check_state()

    def get_state(self) -> dict:
        """Plain-float snapshot (convenient for logging / JSON export later)."""
        x, y, psi = self.eta
        u, v, r = self.nu
        return {
            "t": self.time, "x": x, "y": y, "psi": psi, "u": u, "v": v, "r": r,
            "rudder": self.actuators.rudder, "thrust": self.actuators.thrust,
            "bow_thrust": self.actuators.bow_thrust, "stern_thrust": self.actuators.stern_thrust,
        }

    # ----------------------------------------------------- physics components
    def coriolis_rigid_body(self, nu: np.ndarray) -> np.ndarray:
        """C_RB(nu) nu  for x_g = 0. Pure 'bookkeeping' forces from using a rotating frame."""
        m = self.p.mass
        u, v, r = nu
        return np.array([-m * v * r, m * u * r, 0.0])

    def coriolis_added_mass(self, nu_r: np.ndarray) -> np.ndarray:
        """Added-mass Coriolis/centripetal terms, MMG structure (R3).

        The full ideal-fluid form C_A(nu_r) nu_r (R1) also contains a yaw moment
        (X_udot - Y_vdot) u v (the "Munk moment") and a term Y_rdot u r. Clarke's
        derivatives Y_r', N_v' come from captive model tests that measure the
        TOTAL hydrodynamic force, so those terms are already inside them. Adding
        them again would count them twice and make the ship far too unstable.
        We therefore keep only the terms the MMG method keeps:
            surge:  -m_y v r  = +Y_vdot v r     (sway added mass in a turn)
            sway:   +m_x u r  = -X_udot u r
            yaw:     0        (contained in N_v', N_r')
        Returned as the LEFT-hand-side vector (subtracted in derivatives()).
        """
        p = self.p
        u, v, r = nu_r
        if self.added_mass_coriolis == "full_ideal_fluid":
            a = p.Y_vdot * v + p.Y_rdot * r                      # Fossen (2021) 3-DOF C_A(nu_r) nu_r
            return np.array([a * r, -p.X_udot * u * r, -a * u + p.X_udot * u * v])
        return np.array([p.Y_vdot * v * r, -p.X_udot * u * r, 0.0])

    def surge_resistance_coefficient(self, u_r: float) -> float:
        """C_T = (1+k) * C_F(ITTC-57). Wave resistance is neglected (Froude number < 0.15)."""
        Re = max(abs(u_r) * self.vessel.length / self.fluid.nu_water, 1.0e5)  # floor [NUM]
        C_F = 0.075 / (math.log10(Re) - 2.0) ** 2
        return self.vessel.form_factor * C_F

    def damping(self, nu_r: np.ndarray) -> np.ndarray:
        """d(nu_r) = D(nu_r) nu_r : hydrodynamic resistance/damping forces (positive = opposes motion)."""
        p, rho, L = self.p, self.fluid.rho_water, self.vessel.length
        u, v, r = nu_r

        # Surge: frictional resistance, quadratic in speed
        X = 0.5 * rho * p.wetted_surface * self.surge_resistance_coefficient(u) * u * abs(u)

        # Sway/yaw "lift" damping (Clarke 1983). Dimensional derivative = prime * 0.5 rho L^k U.
        # These are LIFT forces of a hull moving forward, so we use the forward
        # speed |u_r| for U. They vanish smoothly when the ship is not moving ahead
        # or astern; pure sideways motion is then handled only by the cross-flow
        # drag below (avoids counting the same physics twice).
        q = 0.5 * rho * abs(u)
        Y = -(p.Yv_p * q * L ** 2 * v + p.Yr_p * q * L ** 3 * r)
        N = -(p.Nv_p * q * L ** 3 * v + p.Nr_p * q * L ** 4 * r)

        # Cross-flow drag by strip theory: the hull is cut into slices; each slice
        # at position x sees a local sideways velocity v + x r and feels a
        # bluff-body drag 0.5 rho C_d T |v_loc| v_loc dx. Summing the slices gives
        # the sway force and yaw moment, including the v-r coupling. For r = 0 it
        # reduces to Y_|v|v v|v|, for v = 0 to N_|r|r r|r| (see parameters.py).
        # (d is the RESISTING force, so the sign is + here; the physical force is -d.)
        v_loc = v + self._strip_x * r
        dY = self._strip_coef * v_loc * np.abs(v_loc)
        Y += float(np.sum(dY))
        N += float(np.sum(self._strip_x * dY))

        d = np.array([X, Y, N])
        d += p.numerical_damping @ nu_r
        return d

    def actuator_forces(self, nu_r: np.ndarray, act: ActuatorState) -> np.ndarray:
        """tau = forces and moment from propeller, rudder and bow thruster."""
        p, rho, vs = self.p, self.fluid.rho_water, self.vessel
        u_r, v_r, r = nu_r
        T, delta, F_bt = act.thrust, act.rudder, act.bow_thrust

        # 1) Axial inflow at the rudder: water speed behind the hull (wake) plus
        #    part of the propeller slipstream. Actuator-disc momentum theory gives
        #    the far-wake speed V_inf = sqrt(V_a^2 + 2T/(rho A_p)); the rudder sits
        #    close behind the propeller and sees only a fraction kappa of the speed-up.
        #    Astern motion with no ahead thrust -> rudder treated as ineffective.
        V_a = (1.0 - vs.wake_fraction) * max(u_r, 0.0)
        V_inf = math.sqrt(V_a ** 2 + 2.0 * max(T, 0.0) / (rho * p.propeller_disc_area))
        u_R = V_a + vs.slipstream_factor * (V_inf - V_a)

        # 2) Effective angle of attack: the rudder also moves sideways
        #    (v + x_R r), which changes the flow angle. Hull and propeller
        #    straighten the flow, so only gamma_R of that drift angle remains.
        v_R = v_r + p.x_rudder * r
        alpha_R = delta + vs.rudder_flow_straightening * math.atan2(v_R, u_R) if u_R > 1e-6 else delta

        # 3) Rudder normal force (Fujii lift slope, R3). Positive delta (trailing
        #    edge to starboard) pushes the stern to port -> bow turns to starboard.
        U_R2 = u_R ** 2 + v_R ** 2
        F_N = 0.5 * rho * vs.rudder_area * self.rudder_lift_slope * U_R2 * math.sin(alpha_R)

        X_R = -(1.0 - vs.rudder_drag_deduction) * F_N * math.sin(delta)
        Y_R = -(1.0 + vs.rudder_hull_interaction) * F_N * math.cos(delta)
        x_H = vs.rudder_hull_force_x_ratio * vs.length
        N_R = -(p.x_rudder + vs.rudder_hull_interaction * x_H) * F_N * math.cos(delta)

        eta_t = self.bow_thruster_effectiveness(u_r)   # same tunnel-thruster speed effect at both ends
        F_bt = F_bt * eta_t if self.vessel.has_bow_thruster else 0.0
        F_st = act.stern_thrust * eta_t if self.vessel.has_stern_thruster else 0.0
        return np.array([
            T + X_R,
            Y_R + F_bt + F_st,
            N_R + p.x_bow_thruster * F_bt + p.x_stern_thruster * F_st,
        ])

    def bow_thruster_effectiveness(self, u_r: float) -> float:
        """Fraction of rated bow-thruster force delivered at forward speed u_r (1 at rest)."""
        return 1.0 / (1.0 + (u_r / self.vessel.bow_thruster_half_speed) ** 2)

    def derivatives(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        act: ActuatorState,
        current_ne: np.ndarray,
        tau_external: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Right-hand side of the ODE: returns (eta_dot, nu_dot)."""
        psi = eta[2]
        R = rotation_matrix(psi)
        # Current: constant & irrotational in the earth frame -> body components
        nu_c = R.T @ np.array([current_ne[0], current_ne[1], 0.0])
        nu_r = nu - nu_c
        r = nu[2]
        # Time derivative of nu_c seen from the rotating body frame
        nu_c_dot = np.array([r * nu_c[1], -r * nu_c[0], 0.0])

        rhs = (
            self.actuator_forces(nu_r, act)
            + tau_external
            - self.coriolis_rigid_body(nu)
            - self.coriolis_added_mass(nu_r)
            - self.damping(nu_r)
            + self.p.M_A @ nu_c_dot
        )
        nu_dot = self.p.M_inv @ rhs
        eta_dot = R @ nu
        return eta_dot, nu_dot

    # ------------------------------------------------------------ actuators
    def update_actuators(self, cmd: ActuatorCommand, dt: float) -> None:
        """Saturate the command, then move each actuator toward it no faster than its rate limit."""
        v, p = self.vessel, self.p

        def approach(current: float, target: float, rate: float) -> float:
            step = rate * dt
            return current + float(np.clip(target - current, -step, step))

        rudder_target = float(np.clip(cmd.rudder, -p.max_rudder_angle, p.max_rudder_angle))
        thrust_target = float(np.clip(cmd.thrust, -v.max_thrust_astern, v.max_thrust_ahead))
        bt_target = float(np.clip(cmd.bow_thrust, -v.max_bow_thrust, v.max_bow_thrust))
        st_target = float(np.clip(cmd.stern_thrust, -v.max_stern_thrust, v.max_stern_thrust))
        for name, value in (("rudder", cmd.rudder), ("thrust", cmd.thrust), ("bow_thrust", cmd.bow_thrust),
                            ("stern_thrust", cmd.stern_thrust)):
            if not math.isfinite(value):
                raise SimulationError(f"Non-finite actuator command '{name}': {value}")

        self.actuators = ActuatorState(
            rudder=approach(self.actuators.rudder, rudder_target, p.max_rudder_rate),
            thrust=approach(self.actuators.thrust, thrust_target, v.thrust_rate_limit),
            bow_thrust=approach(self.actuators.bow_thrust, bt_target, v.bow_thrust_rate_limit),
            stern_thrust=approach(self.actuators.stern_thrust, st_target, v.stern_thrust_rate_limit),
        )

    # ----------------------------------------------------------- integration
    def step(
        self,
        cmd: ActuatorCommand,
        current_ne: Optional[np.ndarray] = None,
        tau_external: Optional[np.ndarray] = None,
    ) -> dict:
        """Advance the simulation by one time step dt.

        Actuators are updated first and then held constant during the step
        (zero-order hold), exactly like a digital controller driving real hardware.
        """
        current = np.zeros(2) if current_ne is None else np.asarray(current_ne, dtype=float)
        tau_ext = np.zeros(3) if tau_external is None else np.asarray(tau_external, dtype=float)
        if current.shape != (2,) or tau_ext.shape != (3,):
            raise ValueError("current_ne must have shape (2,) and tau_external shape (3,)")

        self.update_actuators(cmd, self.dt)
        act, dt = self.actuators, self.dt

        def f(x: np.ndarray) -> np.ndarray:
            eta_dot, nu_dot = self.derivatives(x[:3], x[3:], act, current, tau_ext)
            return np.concatenate([eta_dot, nu_dot])

        x0 = np.concatenate([self.eta, self.nu])
        if self.integrator == "euler":
            x1 = x0 + dt * f(x0)
        else:  # classical 4th-order Runge-Kutta
            k1 = f(x0)
            k2 = f(x0 + 0.5 * dt * k1)
            k3 = f(x0 + 0.5 * dt * k2)
            k4 = f(x0 + dt * k3)
            x1 = x0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        self.eta, self.nu = x1[:3], x1[3:]
        self.eta[2] = wrap_angle(self.eta[2])
        self.time += dt
        self._check_state()
        return self.get_state()

    def _check_state(self) -> None:
        """Detect a broken simulation. We DETECT and stop; we never silently clip
        velocities, because clipping would violate conservation of momentum."""
        if not (np.all(np.isfinite(self.eta)) and np.all(np.isfinite(self.nu))):
            raise SimulationError(f"Non-finite state at t={self.time:.2f}s: eta={self.eta}, nu={self.nu}")
        speed = math.hypot(self.nu[0], self.nu[1])
        if speed > self.vessel.max_valid_speed:
            raise SimulationError(f"Speed {speed:.2f} m/s exceeds plausibility bound at t={self.time:.2f}s")
        if abs(self.nu[2]) > self.vessel.max_valid_yaw_rate:
            raise SimulationError(f"Yaw rate {self.nu[2]:.3f} rad/s exceeds plausibility bound at t={self.time:.2f}s")

    # ------------------------------------------------------------ diagnostics
    def kinetic_energy(self, nu_r: Optional[np.ndarray] = None) -> float:
        """0.5 nu^T M nu (with no current: total kinetic energy of ship + entrained water)."""
        n = self.nu if nu_r is None else nu_r
        return 0.5 * float(n @ self.p.M @ n)


# --------------------------------------------------------------------------
# Convenience runner (used by tests and scripts/run_manoeuvres.py)
# --------------------------------------------------------------------------
def simulate(
    model: ShipModel,
    command_fn: Callable[[dict], ActuatorCommand],
    duration: float,
    current_ne: Optional[np.ndarray] = None,
    tau_external: Optional[np.ndarray] = None,
    stop_fn: Optional[Callable[[dict], bool]] = None,
) -> dict[str, np.ndarray]:
    """Run the model for `duration` seconds. `command_fn(state) -> ActuatorCommand`.
    Returns a dict of time-series arrays (one entry per recorded sample)."""
    n_steps = int(round(duration / model.dt))
    log = [model.get_state()]
    for _ in range(n_steps):
        state = model.step(command_fn(log[-1]), current_ne, tau_external)
        log.append(state)
        if stop_fn is not None and stop_fn(state):
            break
    return {key: np.array([s[key] for s in log]) for key in log[0]}
