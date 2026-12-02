"""
controllers/ppo_controller.py

Thin wrapper that lets a trained Stable-Baselines3 PPO policy be evaluated
through exactly the same interface as the PID baseline.
Deterministic actions (the mean of the Gaussian policy) are used for evaluation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class PPOController:
    name = "PPO"

    def __init__(self, model_path: str | Path):
        from stable_baselines3 import PPO   # imported lazily: PID-only users need no torch
        self.model_path = str(model_path)
        self.policy = PPO.load(self.model_path, device="cpu")

    def reset(self) -> None:
        pass  # the policy is stateless (feed-forward MLP)

    def act(self, obs: np.ndarray, env) -> np.ndarray:
        action, _ = self.policy.predict(obs, deterministic=True)
        return np.asarray(action, dtype=float)
