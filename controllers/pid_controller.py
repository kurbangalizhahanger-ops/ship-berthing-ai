"""
controllers/pid_controller.py

Conventional baseline: guidance + cascade PID loops + thrust allocation.

ARCHITECTURE (three layers, as in dynamic-positioning / autopilot practice)
  1. Guidance -> set-points
     * Approach path: straight line toward the quay at angle theta that ends
       `standoff` m (centre-line) off the berth, `final_zone` m before the berth.
     * Line-of-sight (LOS) steering gives the desired COURSE chi_d. Wind and
       current make the ship crab, so the desired HEADING is chi_d minus a
       low-pass filtered crab-angle estimate (crab compensation).
     * Braking profile for along-quay speed:
           x_dot_d = sign(e_x) * min( sqrt(2 a_brake |e_x|), k_pos |e_x|, u_max )
     * Final zone: heading 0 and a gentle lateral closing speed
           y_dot_d = min( v0 + k_gap * gap, v_lat_max )   (gap = nearest hull corner to fenders)
  2. PID loops -> desired surge force, sway force and yaw moment [X_d, Y_d, N_d]
     * speed loop   (PI)                          -> X_d
     * heading loop (PID, D on measured yaw rate) -> N_d
     * lateral loop (PI): LOS lateral velocity on approach, closing speed in final zone -> Y_d
  3. Thrust allocation -> actuator commands
     thrust = X_d. Y_d and N_d are shared by rudder side force Y_R, bow thrust F_b
     and stern thrust F_s with weighted least squares (Fossen 2021, ch. 11):
         minimise sum(z_i^2 / w_i)   subject to   A z = [Y_d, N_d]
         A = [[1, 1, 1], [l_R, x_b, x_s]],  w_i = (current capacity of actuator i)^2
     so each actuator is used in proportion to what it can deliver right now
     (rudder capacity depends on inflow; thruster capacity falls with speed).

GAINS: pole placement on the decoupled rigid-body + added-mass inertia m_ii
    speed / lateral PI:  Kp = 2 zeta omega m_ii,  Ki = omega^2 m_ii
    heading PID:         Kp = omega^2 m_33,  Kd = 2 zeta omega m_33,  Ki = omega^3 m_33 / 10
followed by a grid search of bandwidths and guidance parameters on the TRAINING
distribution (scripts/tune_pid.py). See docs/controllers.md.

FAIRNESS: same state information, same 2 s control interval and same actuator
limits as PPO. The PID additionally uses model knowledge (inertia, rudder and
thruster formulas). It uses no wind/current feed-forward; integral action
compensates steady disturbances, which is the conventional approach.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from simulation.ship_model import ActuatorCommand, ShipModel, wrap_angle

DEG = math.pi / 180.0


@dataclass
class PID:
    """Textbook PID with output saturation and conditional-integration anti-windup."""
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    out_limit: float = math.inf          # symmetric limit ...
    out_min: float | None = None         # ... or explicit asymmetric limits (e.g. thrust -72 / +120 kN)
    out_max: float | None = None
    integral: float = 0.0

    def limits(self) -> tuple[float, float]:
        lo = -self.out_limit if self.out_min is None else self.out_min
        hi = self.out_limit if self.out_max is None else self.out_max
        return lo, hi

    def reset(self) -> None:
        self.integral = 0.0

    def update(self, error: float, dt: float, derivative: float = 0.0) -> float:
        """`derivative` = d(error)/dt from measured rates (avoids derivative kick)."""
        lo, hi = self.limits()
        u_trial = self.kp * error + self.ki * (self.integral + error * dt) + self.kd * derivative
        # Anti-windup (conditional integration): do not integrate further into saturation
        if lo <= u_trial <= hi or np.sign(error) != np.sign(u_trial):
            self.integral += error * dt
        u = self.kp * error + self.ki * self.integral + self.kd * derivative
        return float(np.clip(u, lo, hi))


@dataclass
class PIDConfig:
    omega_speed: float = 0.05        # rad/s  speed-loop bandwidth
    omega_heading: float = 0.06      # rad/s  heading-loop bandwidth
    omega_lateral: float = 0.05      # rad/s  lateral-loop bandwidth
    zeta: float = 0.9                # -      damping ratio
    approach_angle_deg: float = 5.0  # deg    path angle toward the quay
    lookahead: float = 120.0         # m      LOS lookahead distance
    standoff: float = 20.0           # m      path ends this far (centre-line) off the berth line
    final_zone: float = 40.0         # m      along-quay distance where the final phase starts
    a_brake: float = 0.005           # m/s^2  planned deceleration (~50 % of full-astern capability)
    k_pos: float = 0.04              # 1/s    linear part of speed profile near the target
    u_max: float = 2.5               # m/s
    v_lat0: float = 0.05             # m/s    lateral closing speed at contact
    k_gap: float = 0.01              # 1/s    lateral speed increase per metre of gap
    v_lat_max: float = 0.20          # m/s
    crab_filter_tau: float = 30.0    # s      low-pass time constant of crab-angle estimate
    crab_max_deg: float = 20.0       # deg

    def to_dict(self) -> dict:
        return asdict(self)


class CascadePIDController:
    name = "PID"

    def __init__(self, model: ShipModel, config: PIDConfig | None = None, dt: float = 2.0):
        self.model, self.cfg, self.dt = model, config or PIDConfig(), dt
        p, v = model.p, model.vessel
        M, c = p.M, self.cfg
        self.speed_pid = PID(kp=2 * c.zeta * c.omega_speed * M[0, 0], ki=c.omega_speed ** 2 * M[0, 0],
                             out_min=-v.max_thrust_astern, out_max=v.max_thrust_ahead)   # real asymmetric limits
        self.heading_pid = PID(kp=c.omega_heading ** 2 * M[2, 2], kd=2 * c.zeta * c.omega_heading * M[2, 2],
                               ki=c.omega_heading ** 3 * M[2, 2] / 10.0, out_limit=15e6)
        self.lateral_pid = PID(kp=2 * c.zeta * c.omega_lateral * M[1, 1], ki=c.omega_lateral ** 2 * M[1, 1],
                               out_limit=v.max_bow_thrust + v.max_stern_thrust)
        x_H = v.rudder_hull_force_x_ratio * v.length
        # N_R = l_R * Y_R  (rudder side force acts near the stern, plus hull interaction)
        self.l_R = (p.x_rudder + v.rudder_hull_interaction * x_H) / (1.0 + v.rudder_hull_interaction)
        self.reset()

    def reset(self) -> None:
        for pid in (self.speed_pid, self.heading_pid, self.lateral_pid):
            pid.reset()
        self.final_phase = False
        self.crab = 0.0

    # ---------------------------------------------------------------- guidance
    def guidance(self, s: dict, xdot: float, ydot: float) -> tuple[float, float, float]:
        c = self.cfg
        x_t, y_t, psi_t = s["target"]
        e_x = x_t - s["x"]
        if not self.final_phase and e_x <= c.final_zone:
            self.final_phase = True
            self.lateral_pid.reset()
        mag = min(math.sqrt(2 * c.a_brake * abs(e_x)), c.k_pos * abs(e_x), c.u_max)
        xdot_d = math.copysign(mag, e_x)
        if self.final_phase:
            gap = max(s["corner_gap"], 0.0)
            return xdot_d, psi_t, min(c.v_lat0 + c.k_gap * gap, c.v_lat_max)

        theta = c.approach_angle_deg * DEG
        # When crabbing, the bow or stern swings (L/2) sin|beta| toward the quay,
        # so the path keeps that much extra clearance.
        swing = 0.5 * self.model.vessel.length * abs(math.sin(self.crab))
        y_path = y_t - c.standoff - swing - math.tan(theta) * max(e_x - c.final_zone, 0.0)
        e_ct = s["y"] - y_path                         # >0: ship is quay-side of the path
        chi_d = theta - math.atan2(e_ct, c.lookahead)  # LOS desired course
        # crab-angle estimate beta = chi - psi, low-pass filtered (only meaningful when moving)
        speed = math.hypot(xdot, ydot)
        if speed > 0.3:
            beta = wrap_angle(math.atan2(ydot, xdot) - s["psi"])
            a = self.dt / (c.crab_filter_tau + self.dt)
            self.crab += a * (beta - self.crab)
        crab = float(np.clip(self.crab, -c.crab_max_deg * DEG, c.crab_max_deg * DEG))
        psi_d = float(np.clip(chi_d - crab, -30 * DEG, 30 * DEG))
        # lateral velocity that keeps the ship on the LOS course; the thrusters help
        # hold it when the ship is slow and the rudder alone cannot (low-speed DP practice)
        ydot_d = max(xdot, 0.0) * math.tan(chi_d)
        return xdot_d, psi_d, ydot_d

    # ----------------------------------------------------------------- control
    def compute(self, s: dict) -> ActuatorCommand:
        psi, u, v, r = s["psi"], s["u"], s["v"], s["r"]
        c_, s_ = math.cos(psi), math.sin(psi)
        xdot, ydot = c_ * u - s_ * v, s_ * u + c_ * v
        xdot_d, psi_d, ydot_d = self.guidance(s, xdot, ydot)

        X_d = self.speed_pid.update(xdot_d - xdot, self.dt)
        N_d = self.heading_pid.update(wrap_angle(psi_d - psi), self.dt, derivative=-r)
        Y_d = self.lateral_pid.update(ydot_d - ydot, self.dt)
        rudder, bow, stern = self.allocate(Y_d, N_d, s)
        return ActuatorCommand(rudder=rudder, thrust=X_d, bow_thrust=bow, stern_thrust=stern)

    def rudder_gain(self, u: float, thrust: float) -> float:
        """k_R such that Y_R ~ -k_R sin(delta) cos(delta) (same formulas as the model)."""
        m, v = self.model, self.model.vessel
        V_a = (1 - v.wake_fraction) * max(u, 0.0)
        V_inf = math.sqrt(V_a ** 2 + 2 * max(thrust, 0.0) / (m.fluid.rho_water * m.p.propeller_disc_area))
        u_R = V_a + v.slipstream_factor * (V_inf - V_a)
        return (1 + v.rudder_hull_interaction) * 0.5 * m.fluid.rho_water * v.rudder_area * m.rudder_lift_slope * u_R ** 2

    def allocate(self, Y_d: float, N_d: float, s: dict) -> tuple[float, float, float]:
        """Weighted least-squares split of (Y_d, N_d) over rudder, bow and stern thrusters."""
        m, v, p = self.model, self.model.vessel, self.model.p
        u = s["u"]
        k_R = self.rudder_gain(u, s["actuators"].thrust)
        eta = m.bow_thruster_effectiveness(u)
        cap = np.array([k_R * math.sin(p.max_rudder_angle) * math.cos(p.max_rudder_angle),
                        v.max_bow_thrust * eta, v.max_stern_thrust * eta]) + 1.0   # +1 N avoids zero weights
        W = np.diag(cap ** 2)
        A = np.array([[1.0, 1.0, 1.0], [self.l_R, p.x_bow_thruster, p.x_stern_thruster]])
        z = W @ A.T @ np.linalg.solve(A @ W @ A.T, np.array([Y_d, N_d]))
        z = np.clip(z, -cap, cap)
        Y_R, F_b, F_s = z
        if k_R > 1.0:
            arg = float(np.clip(-2.0 * Y_R / k_R, -math.sin(2 * p.max_rudder_angle), math.sin(2 * p.max_rudder_angle)))
            rudder = 0.5 * math.asin(arg)
        else:
            rudder = 0.0
        bow = F_b / eta if eta > 1e-3 else 0.0
        stern = F_s / eta if eta > 1e-3 else 0.0
        return (rudder, float(np.clip(bow, -v.max_bow_thrust, v.max_bow_thrust)),
                float(np.clip(stern, -v.max_stern_thrust, v.max_stern_thrust)))
