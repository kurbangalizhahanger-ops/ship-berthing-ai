"""
scripts/tune_pid.py

Grid-search tuning of the PID baseline on the TRAINING distribution
(random wind/current within the training ranges). Test seeds are never used.

Ranking rule (same priorities as the research question):
    1. highest success rate
    2. lowest mean resultant impact speed over successful episodes
Output:
    data/results/pid_tuning.csv          every configuration and its score
    controllers/pid_tuned.json           the selected configuration

    python scripts/tune_pid.py --episodes 40 --workers 3
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controllers.pid_controller import PIDConfig  # noqa: E402
from experiments.runner import PIDAgent, make_env, run_episode  # noqa: E402

TUNING_SEEDS_START = 600_000
GRID = {
    "omega_heading": [0.04, 0.06, 0.08],
    "omega_lateral": [0.04, 0.06],
    "approach_angle_deg": [3.0, 5.0, 7.0],
    "v_lat0": [0.03, 0.05],
    "k_gap": [0.01, 0.02],
}


def evaluate(params: dict, n: int) -> dict:
    cfg = replace(PIDConfig(), **params)
    env = make_env()
    agent = PIDAgent(env, cfg)
    ms = [run_episode(env, agent, TUNING_SEEDS_START + i) for i in range(n)]
    succ = [m for m in ms if m["success"]]
    return {**params,
            "success_rate": len(succ) / n,
            "collision_rate": float(np.mean([m["collision"] for m in ms])),
            "mean_impact_success": float(np.mean([m["resultant_impact_speed"] for m in succ])) if succ else float("nan"),
            "mean_time_success": float(np.mean([m["time"] for m in succ])) if succ else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    combos = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    print(f"{len(combos)} configurations x {args.episodes} episodes")
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(evaluate, combos, [args.episodes] * len(combos)))
    results.sort(key=lambda r: (-r["success_rate"], np.nan_to_num(r["mean_impact_success"], nan=9.9)))
    out = ROOT / "data" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pid_tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    best = results[0]
    cfg = replace(PIDConfig(), **{k: best[k] for k in GRID})
    (ROOT / "controllers" / "pid_tuned.json").write_text(json.dumps(
        {"config": cfg.to_dict(), "tuning_score": best, "grid": GRID,
         "episodes_per_config": args.episodes, "seeds": [TUNING_SEEDS_START, TUNING_SEEDS_START + args.episodes - 1]},
        indent=2))
    for r in results[:5]:
        print(r)


if __name__ == "__main__":
    main()
