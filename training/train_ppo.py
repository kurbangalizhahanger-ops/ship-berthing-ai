"""
training/train_ppo.py

Train a PPO berthing policy with Stable-Baselines3.
Used both locally and from the Colab notebook (training/train_ppo.ipynb).

    python training/train_ppo.py --timesteps 5000000 --n-envs 8 --seed 0

Outputs (in --out, default models/ppo_berthing):
    final_model.zip, best_model.zip (best validation success rate),
    checkpoints/*.zip, monitor/*.csv (training episodes), validation.csv,
    training_config.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402
import stable_baselines3  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from dataclasses import replace  # noqa: E402

from simulation.environment import PRECISION_REWARD, BerthingEnv, EnvConfig  # noqa: E402

# In-training validation seeds. The final model selection (training/select_model.py)
# uses a DISJOINT set (910000-910099), and the test seeds start at 20000.
VALIDATION_SEEDS = list(range(900_000, 900_030))
REWARD_VARIANTS = {"default": None, "precision": PRECISION_REWARD}

PPO_HYPERPARAMETERS = dict(
    learning_rate=3e-4,      # Adam step size (linearly decayed to 0 below)
    n_steps=1024,            # steps collected per env before each update (x n_envs)
    batch_size=256,          # minibatch size for gradient steps
    n_epochs=10,             # passes over each batch of experience
    gamma=0.995,             # discount: effective horizon ~ 1/(1-gamma) = 200 steps = 400 s
    gae_lambda=0.95,         # GAE bias/variance trade-off
    clip_range=0.2,          # PPO trust region: policy ratio clipped to [0.8, 1.2]
    ent_coef=0.0,            # no extra entropy bonus; exploration from Gaussian policy noise
    vf_coef=0.5,
    max_grad_norm=0.5,
)
POLICY_KWARGS = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh, log_std_init=-0.5)


def env_config(variant: str) -> EnvConfig:
    cfg = EnvConfig()
    return cfg if REWARD_VARIANTS[variant] is None else replace(cfg, reward=REWARD_VARIANTS[variant])


def make_env(rank: int, seed: int, monitor_dir: Path, variant: str = "default"):
    def _init():
        env = BerthingEnv(env_config(variant))
        env = Monitor(env, str(monitor_dir / f"env_{rank}"), info_keywords=("outcome",))
        env.reset(seed=seed + rank)
        return env
    return _init


class ValidationCallback(BaseCallback):
    """Every `freq` steps: deterministic rollouts on fixed validation seeds.
    Saves the model with the highest validation success rate (ties -> higher reward)."""

    def __init__(self, out: Path, freq: int, variant: str = "default"):
        super().__init__()
        self.out, self.freq = out, freq
        self.env = BerthingEnv(env_config(variant))
        self.best = (-1.0, -np.inf)
        self.rows = []
        self.last = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last < self.freq:
            return True
        self.last = self.num_timesteps
        outcomes, rewards = [], []
        for seed in VALIDATION_SEEDS:
            obs, _ = self.env.reset(seed=seed)
            done, total = False, 0.0
            while not done:
                a, _ = self.model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = self.env.step(a)
                total += r
                done = term or trunc
            outcomes.append(info["outcome"])
            rewards.append(total)
        sr = float(np.mean([o == "success" for o in outcomes]))
        row = {"timesteps": self.num_timesteps, "success_rate": sr, "mean_reward": float(np.mean(rewards)),
               **{f"n_{k}": outcomes.count(k) for k in ("success", "hard_contact", "timeout", "out_of_bounds", "sim_error")}}
        self.rows.append(row)
        print(f"[validation] {row}", flush=True)
        with open(self.out / "validation.csv", "w") as f:
            f.write(",".join(row.keys()) + "\n")
            for rr in self.rows:
                f.write(",".join(str(v) for v in rr.values()) + "\n")
        if (sr, row["mean_reward"]) > self.best:
            self.best = (sr, row["mean_reward"])
            self.model.save(self.out / "best_model")
        return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=5_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(ROOT / "models" / "ppo_berthing"))
    ap.add_argument("--val-freq", type=int, default=250_000)
    ap.add_argument("--dummy", action="store_true", help="single-process vec env (debugging / notebooks)")
    ap.add_argument("--reward-variant", choices=sorted(REWARD_VARIANTS), default="default")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "monitor").mkdir(parents=True, exist_ok=True)
    stable_baselines3.common.utils.set_random_seed(args.seed)

    env_fns = [make_env(i, args.seed * 1000, out / "monitor", args.reward_variant) for i in range(args.n_envs)]
    vec = DummyVecEnv(env_fns) if args.dummy or args.n_envs == 1 else SubprocVecEnv(env_fns, start_method="spawn")

    hp = dict(PPO_HYPERPARAMETERS)
    lr0 = hp.pop("learning_rate")
    model = PPO("MlpPolicy", vec, learning_rate=lambda progress: lr0 * progress, policy_kwargs=POLICY_KWARGS,
                seed=args.seed, verbose=0, device="cpu", **hp)

    config = {
        "algorithm": "PPO (Stable-Baselines3)", "timesteps": args.timesteps, "n_envs": args.n_envs,
        "seed": args.seed, "hyperparameters": {"learning_rate": f"{lr0} linearly decayed to 0", **hp},
        "policy": {"net_arch": "pi [256,256], vf [256,256]", "activation": "tanh", "log_std_init": -0.5},
        "reward_variant": args.reward_variant,
        "env_config": json.loads(json.dumps(asdict(env_config(args.reward_variant)), default=str)),
        "validation_seeds": [VALIDATION_SEEDS[0], VALIDATION_SEEDS[-1]],
        "versions": {"python": platform.python_version(), "stable_baselines3": stable_baselines3.__version__,
                     "gymnasium": gym.__version__, "torch": torch.__version__, "numpy": np.__version__},
    }
    (out / "training_config.json").write_text(json.dumps(config, indent=2))

    callbacks = [CheckpointCallback(save_freq=max(500_000 // args.n_envs, 1), save_path=str(out / "checkpoints"),
                                    name_prefix="ppo"),
                 ValidationCallback(out, args.val_freq, args.reward_variant)]
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)
    model.save(out / "final_model")
    config["wall_clock_seconds"] = time.time() - t0
    (out / "training_config.json").write_text(json.dumps(config, indent=2))
    print(f"Training finished in {config['wall_clock_seconds'] / 60:.1f} min")
    vec.close()


if __name__ == "__main__":
    main()
