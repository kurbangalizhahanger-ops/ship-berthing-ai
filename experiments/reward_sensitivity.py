"""
experiments/reward_sensitivity.py

Reward-weight sensitivity WITHOUT retraining. Retraining PPO for every weight
setting would cost hours each, so instead we check whether the reward keeps
ranking reference behaviours in the intended order when each weight is
scaled x0.5 and x2:

    successful berthing (PID)  >  "aggressive" PID (2x speed)  >  stop-and-wait  /  drift into quay

If the ordering is robust, the learning signal does not hinge on a lucky choice
of one weight. (Full retraining sensitivity is listed as future work.)

    python experiments/reward_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controllers.pid_controller import PIDConfig  # noqa: E402
from experiments.run_comparison import load_pid_config  # noqa: E402
from experiments.runner import PIDAgent, make_env, run_episode  # noqa: E402
from simulation.environment import EnvConfig, RewardWeights  # noqa: E402

SEEDS = list(range(800_000, 800_010))


class Stop:
    name = "stop-and-wait"
    def reset(self): pass
    def act(self, obs, env): return np.array([0.0, -1.0 if env.model.nu[0] > 0.05 else 0.0, 0.0, 0.0])


class Drift:
    name = "do-nothing"
    def reset(self): pass
    def act(self, obs, env): return np.zeros(4)


def returns(weights: RewardWeights) -> dict:
    cfg = replace(EnvConfig(), reward=weights)
    env = make_env(config=cfg)
    tuned = load_pid_config()
    aggressive = replace(tuned, a_brake=tuned.a_brake * 4, v_lat0=0.25, k_gap=0.05, v_lat_max=0.5)
    agents = {"PID (tuned)": PIDAgent(env, tuned), "PID (aggressive)": PIDAgent(env, aggressive),
              "stop-and-wait": Stop(), "do-nothing": Drift()}
    out = {}
    for name, ag in agents.items():
        ms = [run_episode(env, ag, s) for s in SEEDS]
        out[name] = {"mean_return": float(np.mean([m["total_reward"] for m in ms])),
                     "success_rate": float(np.mean([m["success"] for m in ms]))}
    return out


def main() -> None:
    base = RewardWeights()
    rows = [{"variant": "baseline", **{k: v["mean_return"] for k, v in returns(base).items()}}]
    for f in fields(RewardWeights):
        for factor in (0.5, 2.0):
            w = replace(base, **{f.name: getattr(base, f.name) * factor})
            r = returns(w)
            rows.append({"variant": f"{f.name} x{factor}", **{k: v["mean_return"] for k, v in r.items()}})
            print(rows[-1], flush=True)
    ok = 0
    for r in rows:
        r["ordering_ok"] = bool(r["PID (tuned)"] > r["PID (aggressive)"] and
                                r["PID (tuned)"] > max(r["stop-and-wait"], r["do-nothing"]))
        ok += r["ordering_ok"]
    out = ROOT / "data" / "results"
    (out / "reward_sensitivity.json").write_text(json.dumps({"seeds": [SEEDS[0], SEEDS[-1]], "rows": rows,
                                                             "ordering_ok": f"{ok}/{len(rows)}"}, indent=2))
    print(f"ordering preserved in {ok}/{len(rows)} variants")


if __name__ == "__main__":
    main()
