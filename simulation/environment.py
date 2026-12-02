"""
simulation/environment.py

Gymnasium environment: berth HV-100 starboard-side-to at a straight quay.

BERTH GEOMETRY (earth frame, NED)
    * The quay's fender line is the North-South line  y = 0.  Water is at y < 0.
    * Target: ship centre at (x_t, y_t) = (0, -B/2) with heading 0 (bow North),
      i.e. starboard side lying against the fenders.
    * The ship starts 420-550 m South of the berth, 32-62 m off the berth line,
      moving ahead at 1.2-2.0 m/s (about 2.3-3.9 kn). These ranges are chosen so
      that stopping is physically possible: full astern decelerates the ship by
      at most ~0.0095 m/s^2, so stopping from 2.0 m/s needs > 210 m.

SAFE BERTHING ENVELOPE (evaluated at the first hull contact with the fender line)
    |x - x_t|            <= 10 m      along-quay position error
    |heading error|      <= 5 deg
    lateral impact speed  <= 0.15 m/s  (normal to the quay, at the contact corner)
    longitudinal speed    <= 0.20 m/s  (along the quay, at the contact corner)
    |yaw rate|            <= 0.2 deg/s
  The 0.15 m/s limit is of the same order as design berthing velocities used for
  small ships in favourable conditions in fender design guidance (PIANC 2002); the
  exact value is an assumption of this project. Contact outside the envelope is a
  COLLISION ("hard_contact"), never a success.

The same environment is used by both controllers: PPO acts through `step(action)`,
the PID controller computes an ActuatorCommand that is converted to the same
normalised action with `command_to_action()`.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from simulation.disturbances import KNOT, DisturbanceModel, EnvironmentConditions, WindageParameters
from simulation.parameters import FluidParameters, VesselParameters
from simulation.ship_model import ActuatorCommand, ActuatorState, ShipModel, SimulationError, wrap_angle

DEG = math.pi / 180.0


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BerthEnvelope:
    position_tol: float = 10.0          # m
    heading_tol: float = 5.0 * DEG      # rad
    lateral_speed_max: float = 0.15     # m/s
    longitudinal_speed_max: float = 0.20  # m/s
    yaw_rate_max: float = 0.2 * DEG     # rad/s


@dataclass(frozen=True)
class RewardWeights:
    """Every weight is explained in docs/environment_and_reward.md."""
    shaping_distance: float = 3.0       # potential: -w * rho / 100 m
    shaping_heading: float = 1.0        # potential: -w * near(rho) * |e_psi| / 10 deg
    time_penalty: float = 0.01          # per second
    overspeed: float = 0.1              # per (m/s above safe speed) per second
    lateral_overspeed: float = 0.5      # per (m/s above safe lateral speed) per second
    effort: float = 0.002               # per normalised (thrust^2 + bow^2) per second
    smoothness: float = 0.02            # per squared change of normalised action
    success_bonus: float = 10.0
    success_quality: float = 5.0        # up to +5 for a soft, accurate berthing
    # how the quality score q in [0, 1] is built (weights of normalised errors):
    q_lateral: float = 0.5              # lateral contact speed / 0.15 m/s
    q_position: float = 0.25            # |along-quay error| / 10 m
    q_heading: float = 0.25             # |heading error| / 5 deg
    q_longitudinal: float = 0.0         # longitudinal contact speed / 0.20 m/s
    collision_penalty: float = 10.0
    collision_speed_penalty: float = 10.0   # per m/s resultant impact speed (capped)
    out_of_bounds_penalty: float = 10.0
    timeout_penalty: float = 10.0


@dataclass(frozen=True)
class TrainingRanges:
    """Disturbance and initial-condition ranges seen during PPO training (and PID tuning)."""
    wind_speed_max: float = 17.0 * KNOT
    gust_intensity: float = 0.10
    current_speed_max: float = 1.1 * KNOT
    current_direction_spread: float = 45.0 * DEG   # around the quay axis (toward 0 or 180 deg)
    x0: tuple = (-550.0, -420.0)
    y0: tuple = (-70.0, -40.0)
    psi0: tuple = (-5.0 * DEG, 10.0 * DEG)
    u0: tuple = (1.2, 2.0)


@dataclass(frozen=True)
class EnvConfig:
    sim_dt: float = 0.25               # s, RK4 step (validated in Milestone 2)
    control_dt: float = 2.0            # s, controller update interval (both controllers)
    max_time: float = 900.0            # s, episode limit
    area_x: tuple = (-700.0, 300.0)    # m, operating area (North limits)
    area_y_min: float = -400.0         # m, operating area (West limit)
    envelope: BerthEnvelope = field(default_factory=BerthEnvelope)
    reward: RewardWeights = field(default_factory=RewardWeights)
    ranges: TrainingRanges = field(default_factory=TrainingRanges)
    # Potential-based shaping F = gamma_s * Phi(s') - Phi(s) (Ng et al. 1999). We use
    # gamma_s = 1: with a negative potential and gamma_s < 1, the term (gamma_s - 1) Phi
    # pays a small bonus for every step spent far away, and a "stop and wait" policy
    # earned a POSITIVE return in testing. With gamma_s = 1 the shaping sums to
    # Phi(end) - Phi(start) over an episode and cannot be farmed.
    shaping_gamma: float = 1.0
    # ---- robustness options (all OFF for training and the main test matrix) ----
    # Sensor noise: Gaussian, re-sampled every control step, applied to what BOTH
    # controllers see (observation for PPO, state_dict for PID). Std values are assumed
    # typical of DGNSS / gyro compass / Doppler log / anemometer accuracy [ASSUM].
    sensor_noise: bool = False
    noise_std: tuple = (0.5, 0.5, 0.3 * DEG, 0.03, 0.03, 0.01 * DEG, 0.5)  # x, y [m], psi [rad], u, v [m/s], r [rad/s], wind [m/s]
    action_delay_steps: int = 0        # commands applied this many control steps late (1 step = 2 s)
    vessel_overrides: tuple = ()       # e.g. (("block_coefficient", 0.84),): plant differs from the design model


# Reward ablation (Discussion 10.2): same task, but success is worth much more when the
# contact is precise and slow, so "touch early and fast" no longer pays.
PRECISION_REWARD = RewardWeights(success_quality=20.0, q_lateral=0.3, q_position=0.45, q_heading=0.1, q_longitudinal=0.15)


def sample_training_conditions(rng: np.random.Generator, r: TrainingRanges) -> EnvironmentConditions:
    """Random wind/current used for training and PID tuning (never the test seeds)."""
    toward_north = rng.random() < 0.5
    base = 0.0 if toward_north else math.pi
    return EnvironmentConditions(
        wind_speed=float(rng.uniform(0, r.wind_speed_max)),
        wind_direction=float(rng.uniform(0, 2 * math.pi)),
        gust_intensity=r.gust_intensity,
        current_speed=float(rng.uniform(0, r.current_speed_max)),
        current_direction=float(wrap_angle(base + rng.uniform(-r.current_direction_spread, r.current_direction_spread))),
    )


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
class BerthingEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}
    OBS_DIM = 24

    def __init__(self, config: Optional[EnvConfig] = None, scenario: Optional[EnvironmentConditions] = None,
                 record: bool = False, render_mode: Optional[str] = None):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.fixed_scenario = scenario          # None -> random training conditions each episode
        self.record = record
        self.render_mode = render_mode
        self.vessel = replace(VesselParameters(), **dict(self.cfg.vessel_overrides))
        self.fluid, self.windage = FluidParameters(), WindageParameters()
        self.model = ShipModel(self.vessel, self.fluid, dt=self.cfg.sim_dt)
        self.n_sub = int(round(self.cfg.control_dt / self.cfg.sim_dt))
        self.target = np.array([0.0, -self.vessel.beam / 2.0, 0.0])
        L, B = self.vessel.length, self.vessel.beam
        self.corners = np.array([[L / 2, B / 2], [L / 2, -B / 2], [-L / 2, B / 2], [-L / 2, -B / 2]])
        # actions: [rudder, propeller thrust, bow thruster, stern thruster], each in [-1, 1]
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(self.OBS_DIM,), dtype=np.float32)

    # ------------------------------------------------------- action mapping
    def action_to_command(self, a: np.ndarray) -> ActuatorCommand:
        a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        v, p = self.vessel, self.model.p
        thrust = a[1] * (v.max_thrust_ahead if a[1] >= 0 else v.max_thrust_astern)
        return ActuatorCommand(rudder=a[0] * p.max_rudder_angle, thrust=thrust,
                               bow_thrust=a[2] * v.max_bow_thrust, stern_thrust=a[3] * v.max_stern_thrust)

    def command_to_action(self, c: ActuatorCommand) -> np.ndarray:
        v, p = self.vessel, self.model.p
        t = c.thrust / (v.max_thrust_ahead if c.thrust >= 0 else v.max_thrust_astern)
        return np.clip(np.array([c.rudder / p.max_rudder_angle, t, c.bow_thrust / v.max_bow_thrust,
                                 c.stern_thrust / v.max_stern_thrust]), -1, 1)

    # ------------------------------------------------------------ geometry
    def corner_states(self) -> tuple[np.ndarray, np.ndarray]:
        """Earth positions and earth velocities of the 4 hull corners."""
        x, y, psi = self.model.eta
        u, v, r = self.model.nu
        c, s = math.cos(psi), math.sin(psi)
        R2 = np.array([[c, -s], [s, c]])
        pos = np.array([x, y]) + self.corners @ R2.T
        vel_body = np.stack([u - r * self.corners[:, 1], v + r * self.corners[:, 0]], axis=1)
        return pos, vel_body @ R2.T

    def corner_gap(self) -> float:
        """Distance from the hull corner nearest the quay to the fender line (m, >0 = clear)."""
        pos, _ = self.corner_states()
        return float(-pos[:, 1].max())

    # ---------------------------------------------------------------- reset
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}
        r = self.cfg.ranges
        self.conditions = options.get("scenario") or self.fixed_scenario or sample_training_conditions(rng, r)
        x0 = rng.uniform(*r.x0); y0 = rng.uniform(*r.y0)
        psi0 = rng.uniform(*r.psi0); u0 = rng.uniform(*r.u0)
        if "initial_state" in options:
            x0, y0, psi0, u0 = options["initial_state"]
        self.disturbance = DisturbanceModel(self.conditions, self.vessel, self.fluid, self.windage,
                                            seed=int(rng.integers(0, 2**31 - 1)))
        # separate generator for sensor noise, so enabling noise never changes start states or gusts
        self.noise_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        # start with the thrust that holds u0 in still water (ship "already on its way")
        T0 = 0.5 * self.fluid.rho_water * self.model.p.wetted_surface * \
            self.model.surge_resistance_coefficient(u0) * u0 * u0
        self.model.reset(eta=[x0, y0, psi0], nu=[u0, 0.0, 0.0], actuators=ActuatorState(0.0, T0, 0.0))
        self.prev_action = self.command_to_action(ActuatorCommand(0.0, T0, 0.0))
        self.cmd_queue = deque([ActuatorCommand(0.0, T0, 0.0)] * self.cfg.action_delay_steps)
        self._update_measurement()
        self.time = 0.0
        self.outcome = None
        self.metrics = {}
        self.effort_integral = 0.0
        self.max_speed = u0
        self.log = [self._log_row(self.prev_action)] if self.record else []
        self.phi = self._potential()
        return self._observation(), {"conditions": self.conditions.to_dict()}

    # ----------------------------------------------------------------- step
    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        cmd = self.action_to_command(action)
        if self.cfg.action_delay_steps > 0:          # actuator / communication delay
            self.cmd_queue.append(cmd)
            cmd = self.cmd_queue.popleft()
        w, env_cfg = self.cfg.reward, self.cfg
        terminated, truncated = False, False
        contact = None
        try:
            for _ in range(self.n_sub):
                tau = self.disturbance.external_forces(self.model.eta, self.model.nu)
                self.model.step(cmd, self.disturbance.current_ne(), tau)
                self.disturbance.advance(self.model.dt)
                contact = self._check_contact()
                if contact is not None:
                    break
        except SimulationError as e:
            self.outcome = "sim_error"
            self.metrics["error"] = str(e)
            terminated = True
        self.time = self.model.time
        U = math.hypot(self.model.nu[0], self.model.nu[1])
        self.max_speed = max(self.max_speed, U)
        act = self.model.actuators
        self.effort_integral += ((act.thrust / self.vessel.max_thrust_ahead) ** 2 +
                                 (act.bow_thrust / self.vessel.max_bow_thrust) ** 2 +
                                 (act.stern_thrust / self.vessel.max_stern_thrust) ** 2 +
                                 (act.rudder / self.model.p.max_rudder_angle) ** 2) * self.cfg.control_dt

        # ---- dense reward ------------------------------------------------
        phi_new = self._potential()
        reward = env_cfg.shaping_gamma * phi_new - self.phi  # potential-based shaping (Ng et al. 1999)
        self.phi = phi_new
        reward -= w.time_penalty * self.cfg.control_dt
        rho = self._distance()
        v_safe = 0.15 + 0.008 * rho                          # m/s: slow down when approaching
        reward -= w.overspeed * max(0.0, U - v_safe) * self.cfg.control_dt
        gap = self.corner_gap()
        _, cvel = self.corner_states()
        v_lat = float(cvel[:, 1].max())                      # fastest corner moving toward the quay
        reward -= w.lateral_overspeed * max(0.0, v_lat - (0.10 + 0.02 * max(gap, 0.0))) * self.cfg.control_dt
        reward -= w.effort * (action[1] ** 2 + action[2] ** 2 + action[3] ** 2) * self.cfg.control_dt
        reward -= w.smoothness * float(np.sum((action - self.prev_action) ** 2))
        self.prev_action = action

        # ---- termination ---------------------------------------------------
        if self.outcome == "sim_error":
            reward -= w.collision_penalty
        elif contact is not None:
            terminated = True
            self.metrics.update(contact)
            if contact["success"]:
                self.outcome = "success"
                e = self.cfg.envelope
                quality = (1.0 - w.q_lateral * contact["lateral_impact_speed"] / e.lateral_speed_max
                           - w.q_position * abs(contact["position_error"]) / e.position_tol
                           - w.q_heading * abs(contact["heading_error"]) / e.heading_tol
                           - w.q_longitudinal * contact["longitudinal_impact_speed"] / e.longitudinal_speed_max)
                reward += w.success_bonus + w.success_quality * max(0.0, quality)
            else:
                self.outcome = "hard_contact"
                reward -= w.collision_penalty + w.collision_speed_penalty * min(contact["resultant_impact_speed"], 1.0)
        elif not self._in_area():
            self.outcome = "out_of_bounds"
            terminated = True
            reward -= w.out_of_bounds_penalty
        elif self.time >= self.cfg.max_time - 1e-9:
            self.outcome = "timeout"
            truncated = True
            reward -= w.timeout_penalty

        self._update_measurement()
        if self.record:
            self.log.append(self._log_row(action))
        info = {"outcome": self.outcome}
        if terminated or truncated:
            info["episode_metrics"] = self.episode_metrics()
        return self._observation(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------- helpers
    def _check_contact(self) -> Optional[dict]:
        pos, vel = self.corner_states()
        i = int(np.argmax(pos[:, 1]))
        if pos[i, 1] < 0.0:
            return None
        e = self.cfg.envelope
        x, y, psi = self.model.eta
        d = {
            "position_error": float(x - self.target[0]),
            "heading_error": float(wrap_angle(psi - self.target[2])),
            "lateral_impact_speed": float(max(vel[i, 1], 0.0)),
            "longitudinal_impact_speed": float(abs(vel[i, 0])),
            "yaw_rate_at_contact": float(self.model.nu[2]),
            "contact_corner": int(i),
        }
        d["resultant_impact_speed"] = math.hypot(d["lateral_impact_speed"], d["longitudinal_impact_speed"])
        # Simplified berthing energy normal to the quay, E = 1/2 (m + m_A,sway) v_lat^2 [kJ].
        # (PIANC-style eccentricity/softness/configuration factors are not applied.)
        d["fender_energy_kJ"] = 0.5 * (self.model.p.mass - self.model.p.Y_vdot) * d["lateral_impact_speed"] ** 2 / 1e3
        d["violations"] = ",".join(k for k, bad in (
            ("position", abs(d["position_error"]) > e.position_tol),
            ("heading", abs(d["heading_error"]) > e.heading_tol),
            ("lateral_speed", d["lateral_impact_speed"] > e.lateral_speed_max),
            ("longitudinal_speed", d["longitudinal_impact_speed"] > e.longitudinal_speed_max),
            ("yaw_rate", abs(d["yaw_rate_at_contact"]) > e.yaw_rate_max)) if bad)
        d["success"] = bool(
            abs(d["position_error"]) <= e.position_tol
            and abs(d["heading_error"]) <= e.heading_tol
            and d["lateral_impact_speed"] <= e.lateral_speed_max
            and d["longitudinal_impact_speed"] <= e.longitudinal_speed_max
            and abs(d["yaw_rate_at_contact"]) <= e.yaw_rate_max
        )
        return d

    def _distance(self) -> float:
        x, y, _ = self.model.eta
        return math.hypot(x - self.target[0], y - self.target[1])

    def _potential(self) -> float:
        w = self.cfg.reward
        rho = self._distance()
        e_psi = abs(wrap_angle(self.model.eta[2] - self.target[2]))
        near = math.exp(-rho / 50.0)          # heading matters only close to the berth
        return -w.shaping_distance * rho / 100.0 - w.shaping_heading * near * e_psi / (10 * DEG)

    def _in_area(self) -> bool:
        x, y, _ = self.model.eta
        return self.cfg.area_x[0] <= x <= self.cfg.area_x[1] and y >= self.cfg.area_y_min

    def _update_measurement(self) -> None:
        """What the sensors report this control step (true state, plus noise if enabled)."""
        x, y, psi = self.model.eta
        u, v, r = self.model.nu
        ws = self.disturbance.current_wind_speed
        m = np.array([x, y, psi, u, v, r, ws])
        if self.cfg.sensor_noise:
            m = m + self.noise_rng.normal(0.0, 1.0, 7) * np.array(self.cfg.noise_std)
            m[6] = max(m[6], 0.0)
        self.meas = m

    def _measured_corner_gap(self) -> float:
        x, y, psi = self.meas[:3]
        c, s = math.cos(psi), math.sin(psi)
        ys = y + self.corners[:, 0] * s + self.corners[:, 1] * c
        return float(-ys.max())

    def _observation(self) -> np.ndarray:
        x, y, psi, u, v, r = self.meas[:6]
        c, s = math.cos(psi), math.sin(psi)
        e_psi = wrap_angle(psi - self.target[2])
        xd, yd = c * u - s * v, s * u + c * v
        cond = self.conditions
        ws = self.meas[6]
        gamma_w = wrap_angle(cond.wind_direction - psi)        # wind FROM, relative to bow
        cur = self.disturbance.current_ne()
        cu, cv = c * cur[0] + s * cur[1], -s * cur[0] + c * cur[1]
        act = self.model.actuators
        obs = np.array([
            (x - self.target[0]) / 100.0, (y - self.target[1]) / 50.0, min(self._measured_corner_gap(), 100.0) / 20.0,
            math.sin(e_psi), math.cos(e_psi),
            u / 2.0, v / 0.5, r / 0.02, xd / 2.0, yd / 0.5,
            ws / 10.0, math.sin(gamma_w), math.cos(gamma_w), cu / 0.5, cv / 0.5,
            act.rudder / self.model.p.max_rudder_angle,
            act.thrust / self.vessel.max_thrust_ahead, act.bow_thrust / self.vessel.max_bow_thrust,
            act.stern_thrust / self.vessel.max_stern_thrust,
            *self.prev_action,
            1.0 - self.time / self.cfg.max_time,
        ], dtype=np.float32)
        return np.clip(obs, -10.0, 10.0)

    def _log_row(self, action) -> dict:
        x, y, psi = self.model.eta
        u, v, r = self.model.nu
        act = self.model.actuators
        return {
            "t": round(self.model.time, 3), "x": x, "y": y, "psi": psi, "u": u, "v": v, "r": r,
            "rudder": act.rudder, "thrust": act.thrust, "bow_thrust": act.bow_thrust,
            "stern_thrust": act.stern_thrust,
            "rudder_cmd": float(action[0]) * self.model.p.max_rudder_angle,
            "engine_cmd": float(action[1]),
            "bow_cmd": float(action[2]),
            "stern_cmd": float(action[3]),
            "wind_speed": self.disturbance.current_wind_speed,
            "distance": self._distance(),
        }

    def episode_metrics(self) -> dict:
        x, y, psi = self.model.eta
        m = {
            "outcome": self.outcome,
            "success": self.outcome == "success",
            "collision": self.outcome == "hard_contact",
            "time": self.time,
            "max_speed": self.max_speed,
            "control_effort": self.effort_integral,
            "final_position_error": math.hypot(x - self.target[0], y - self.target[1]),
            "final_along_error": abs(x - self.target[0]),
            "final_heading_error_deg": abs(math.degrees(wrap_angle(psi - self.target[2]))),
        }
        m.update({k: v for k, v in self.metrics.items() if k != "success"})
        return m

    def state_dict(self) -> dict:
        """Measured state for the PID controller: the same information PPO observes
        (including the same sensor noise when enabled), unnormalised."""
        x, y, psi, u, v, r = (float(q) for q in self.meas[:6])
        return {"x": x, "y": y, "psi": psi, "u": u, "v": v, "r": r, "t": self.time,
                "target": self.target.copy(), "corner_gap": self._measured_corner_gap(),
                "actuators": self.model.actuators}

    def render(self):
        x, y, psi = self.model.eta
        return (f"t={self.time:6.1f}s x={x:8.1f} y={y:7.1f} psi={math.degrees(psi):6.1f}deg "
                f"u={self.model.nu[0]:5.2f} gap={self.corner_gap():6.1f} outcome={self.outcome}")
