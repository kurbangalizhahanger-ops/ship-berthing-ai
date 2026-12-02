"""
training/select_model.py

Model selection on VALIDATION data only (never the test seeds).
Validation success measured on only 30 seeds during training is noisy (±18 %
at p = 0.5), so after training we re-score every saved checkpoint on 100
validation seeds under random training-distribution conditions and copy the
best one to models/ppo_berthing/selected_model.zip.

    python training/select_model.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Disjoint from the in-training validation seeds (900000-900029) that chose best_model.zip,
# so the final choice is not biased toward the checkpoint that already won on those seeds.
SELECTION_SEEDS = list(range(910_000, 910_100))     # test seeds start at 20 000


def score(path: str) -> dict:
    from controllers.ppo_controller import PPOController
    from experiments.runner import make_env, run_episode
    env = make_env()
    agent = PPOController(path)
    ms = [run_episode(env, agent, s) for s in SELECTION_SEEDS]
    succ = [m for m in ms if m["success"]]
    contact = [m["resultant_impact_speed"] for m in ms if m["outcome"] in ("success", "hard_contact")]
    return {"model": Path(path).name, "success_rate": len(succ) / len(ms),
            "collision_rate": float(np.mean([m["collision"] for m in ms])),
            "mean_impact_speed": float(np.mean(contact)) if contact else float("nan"),
            "mean_return": float(np.mean([m["total_reward"] for m in ms]))}


def timesteps_of(path: Path, d: Path):
    """Training steps of a candidate: from its file name, or from the training logs."""
    import re
    m = re.search(r"_(\d+)_steps", path.name)
    if m:
        return int(m.group(1))
    if path.name == "best_model.zip" and (d / "validation.csv").exists():
        import pandas as pd
        v = pd.read_csv(d / "validation.csv")
        best = v.sort_values(["success_rate", "mean_reward"], ascending=False).iloc[0]   # same rule as the callback
        return int(best["timesteps"])
    if path.name == "final_model.zip" and (d / "training_config.json").exists():
        return json.loads((d / "training_config.json").read_text())["timesteps"]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "models" / "ppo_berthing"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    d = Path(args.dir)
    cands = sorted((d / "checkpoints").glob("*.zip")) + [p for p in (d / "best_model.zip", d / "final_model.zip") if p.exists()]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(score, map(str, cands)))
    for r in res:
        r["timesteps"] = timesteps_of(Path(r["model"]), d)
    res.sort(key=lambda r: (-r["success_rate"], r["collision_rate"], r["mean_impact_speed"]))
    for r in res:
        print(r)
    best = res[0]["model"]
    src = next(p for p in cands if p.name == best)
    shutil.copy(src, d / "selected_model.zip")
    (d / "model_selection.json").write_text(json.dumps(
        {"rule": "highest success on 100 validation seeds, then lowest collision rate, then lowest impact speed",
         "seeds": [SELECTION_SEEDS[0], SELECTION_SEEDS[-1]], "selected": best,
         "selected_timesteps": res[0]["timesteps"], "candidates": res}, indent=2))
    print("selected:", best)


if __name__ == "__main__":
    main()
