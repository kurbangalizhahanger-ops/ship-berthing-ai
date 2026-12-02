"""
training/seed_variance.py

Evaluates EXTRA PPO training runs exactly like the main run, so the report can
state how much the headline depends on the training seed, and test the reward
hypothesis (ablation).

For every run directory:
  1. select its checkpoint on the selection seeds (910000-910099; same rule as
     training/select_model.py, candidates = all 0.5 M checkpoints + best + final);
  2. evaluate the frozen selected model on the TEST seeds of the in-distribution
     scenarios (S1-S8, D1-D3; 50 episodes each), exactly as in run_comparison.py.

    python training/seed_variance.py --runs models/ppo_berthing models/ppo_seed1 models/ppo_seed2 \
                                     --ablation models/ppo_precision
Writes data/results/seed_variance.json and data/results/reward_ablation.json.
With 3 seeds we report the range, not a confidence interval.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.scenarios import N_TEST_EPISODES, SCENARIOS, TEST_SEED_START  # noqa: E402
from training.select_model import SELECTION_SEEDS, score, timesteps_of  # noqa: E402

IN_DIST = [s.sid for s in SCENARIOS if s.group in ("matrix", "direction")]
GROUPS = {"unseen": [s.sid for s in SCENARIOS if s.group == "unseen"],
          "robustness": [s.sid for s in SCENARIOS if s.group == "robustness"]}


def candidates(d: Path) -> list[Path]:
    return sorted((d / "checkpoints").glob("*.zip")) + [p for p in (d / "best_model.zip", d / "final_model.zip") if p.exists()]


def test_job(job):
    model, sid, n = job
    from controllers.ppo_controller import PPOController
    from experiments.runner import make_env, run_episode
    from experiments.scenarios import SCENARIO_BY_ID
    sc = SCENARIO_BY_ID[sid]
    env = make_env(sc.conditions(), config=sc.env_config())   # always the DEFAULT task definition
    agent = PPOController(model)
    return [run_episode(env, agent, TEST_SEED_START + i, sc.conditions()) for i in range(n)]


def evaluate_run(d: Path, ex, n: int, extra_groups: bool = False) -> dict:
    cands = candidates(d)
    scores = list(ex.map(score, map(str, cands)))
    for s, c in zip(scores, cands):
        s["timesteps"] = timesteps_of(c, d)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i]["success_rate"], scores[i]["collision_rate"], scores[i]["mean_impact_speed"]))
    best = cands[order[0]]
    eps = [m for chunk in ex.map(test_job, [(str(best), sid, n) for sid in IN_DIST]) for m in chunk]
    contact = [m["resultant_impact_speed"] for m in eps if m["outcome"] in ("success", "hard_contact")]
    succ = [m for m in eps if m["success"]]
    cfg = json.loads((d / "training_config.json").read_text())
    groups = {}
    if extra_groups:                       # out-of-distribution groups (used for the reward ablation)
        for g, sids in GROUPS.items():
            ge = [m for chunk in ex.map(test_job, [(str(best), sid, n) for sid in sids]) for m in chunk]
            groups[g] = {"success_rate": float(np.mean([m["success"] for m in ge])),
                         "collision_rate": float(np.mean([m["collision"] for m in ge]))}
    return {"groups": groups, "run": d.name, "seed": cfg["seed"], "reward_variant": cfg.get("reward_variant", "default"),
            "selected": best.name, "timesteps": scores[order[0]]["timesteps"],
            "selection_success": scores[order[0]]["success_rate"], "n_candidates": len(cands),
            "test_episodes": len(eps), "test_success_rate": len(succ) / len(eps),
            "test_collision_rate": float(np.mean([m["collision"] for m in eps])),
            "test_median_impact_speed": float(np.median(contact)) if contact else float("nan"),
            "test_mean_position_error_success": float(np.mean([abs(m["position_error"]) for m in succ])) if succ else float("nan"),
            "test_mean_time_success": float(np.mean([m["time"] for m in succ])) if succ else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["models/ppo_berthing", "models/ppo_seed1", "models/ppo_seed2"])
    ap.add_argument("--ablation", nargs="*", default=["models/ppo_precision"])
    ap.add_argument("--episodes", type=int, default=N_TEST_EPISODES)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = ROOT / "data" / "results"
    with ProcessPoolExecutor(args.workers) as ex:
        runs = [evaluate_run(ROOT / r, ex, args.episodes) for r in args.runs if (ROOT / r / "training_config.json").exists()]
        for r in runs:
            print(r)
        srs = [r["test_success_rate"] for r in runs]
        (out / "seed_variance.json").write_text(json.dumps({
            "description": "each run: checkpoint selected on seeds 910000-910099, then evaluated on the in-distribution TEST scenarios",
            "episodes": len(IN_DIST) * args.episodes, "scenarios": IN_DIST,
            "test_seeds": [TEST_SEED_START, TEST_SEED_START + args.episodes - 1],
            "selection_seeds": [SELECTION_SEEDS[0], SELECTION_SEEDS[-1]], "runs": runs,
            "success_min": min(srs), "success_max": max(srs), "success_mean": float(np.mean(srs))}, indent=2))
        abl = [evaluate_run(ROOT / r, ex, args.episodes, extra_groups=True) for r in args.ablation if (ROOT / r / "training_config.json").exists()]
        for r in abl:
            print(r)
        if abl:
            (out / "reward_ablation.json").write_text(json.dumps({
                "description": "same evaluation as seed_variance.json for PPO trained with the PRECISION reward variant",
                "baseline_run": runs[0] if runs else None, "ablation_runs": abl}, indent=2))


if __name__ == "__main__":
    main()
