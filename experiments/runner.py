"""
experiments/runner.py

One function runs one episode for ANY controller, so PPO and PID are evaluated
by identical code: same environment, same seed -> same initial state and the
same gust sequence, same 1 Hz control rate, same action mapping and limits.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from controllers.pid_controller import CascadePIDController, PIDConfig
from simulation.disturbances import EnvironmentConditions
from simulation.environment import BerthingEnv, EnvConfig
from simulation.ship_model import ShipModel


class PIDAgent:
    """Adapter: PID computes an ActuatorCommand; we convert it to the env's normalised action."""
    name = "PID"

    def __init__(self, env: BerthingEnv, config: Optional[PIDConfig] = None):
        # The PID's gains and thrust allocation use the NOMINAL design model, not the
        # simulated plant: in model-mismatch tests it must not know the true parameters.
        design_model = ShipModel(dt=env.cfg.sim_dt)
        self.ctrl = CascadePIDController(design_model, config, dt=env.cfg.control_dt)

    def reset(self) -> None:
        self.ctrl.reset()

    def act(self, obs: np.ndarray, env: BerthingEnv) -> np.ndarray:
        return env.command_to_action(self.ctrl.compute(env.state_dict()))


def run_episode(env: BerthingEnv, agent, seed: int, scenario: Optional[EnvironmentConditions] = None) -> dict:
    """Run one episode; returns episode metrics (+ trajectory log if env.record)."""
    obs, info = env.reset(seed=seed, options={"scenario": scenario} if scenario else None)
    agent.reset()
    total_reward, done = 0.0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs, env))
        total_reward += reward
        done = terminated or truncated
    m = dict(info["episode_metrics"])
    m.update(seed=seed, controller=agent.name, total_reward=total_reward)
    if env.record:
        m["log"] = env.log
        m["conditions"] = env.conditions.to_dict()
    return m


def make_env(scenario: Optional[EnvironmentConditions] = None, record: bool = False,
             config: Optional[EnvConfig] = None) -> BerthingEnv:
    return BerthingEnv(config=config, scenario=scenario, record=record)
