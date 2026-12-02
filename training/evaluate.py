"""
training/evaluate.py

Quick evaluation of a trained PPO model (and optionally the PID baseline) on
random conditions from the TRAINING distribution, over several seeds.
This is a development check; the final, reported test is experiments/run_comparison.py.

    python training/evaluate.py --model models/ppo_berthing/best_model.zip --episodes 50 --pid
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controllers.ppo_controller import PPOController  # noqa: E402
from experiments.run_comparison import DEFAULT_MODEL, load_pid_config  # noqa: E402
from experiments.runner import PIDAgent, make_env, run_episode  # noqa: E402

EVAL_SEED_START = 700_000   # distinct from training, validation, tuning and test seeds


def evaluate(agent_factory, n: int) -> dict:
    env = make_env()
    agent = agent_factory(env)
    ms = [run_episode(env, agent, EVAL_SEED_START + i) for i in range(n)]
    out = collections.Counter(m["outcome"] for m in ms)
    contact = [m["resultant_impact_speed"] for m in ms if m["outcome"] in ("success", "hard_contact")]
    return {"episodes": n, "outcomes": dict(out), "success_rate": out["success"] / n,
            "mean_impact_speed": float(np.mean(contact)) if contact else float("nan"),
            "mean_return": float(np.mean([m["total_reward"] for m in ms]))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--pid", action="store_true", help="also evaluate the PID baseline")
    args = ap.parse_args()
    print("PPO:", evaluate(lambda env: PPOController(args.model), args.episodes))
    if args.pid:
        print("PID:", evaluate(lambda env: PIDAgent(env, load_pid_config()), args.episodes))


if __name__ == "__main__":
    main()
