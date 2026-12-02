"""
experiments/parameter_sensitivity.py

One-at-a-time sensitivity of the RESULTS to uncertain physical parameters.
Several hydrodynamic coefficients are assumptions (docs/model_derivation.md). Here
the simulated plant is changed one parameter at a time (low / high value) while both
controllers stay exactly as designed/trained, to see whether the comparison
depends on those assumptions.

    python experiments/parameter_sensitivity.py --episodes 50 --workers 8
Output: data/results/parameter_sensitivity.csv
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_comparison import DEFAULT_MODEL, load_pid_config  # noqa: E402
from experiments.scenarios import SCENARIO_BY_ID, TEST_SEED_START  # noqa: E402

# parameter -> (low, nominal, high); all are [ASSUM] values in simulation/parameters.py
PARAMETERS = {
    "crossflow_drag_coefficient": (0.6, 0.8, 1.0),
    "bow_thruster_half_speed": (1.0, 1.5, 2.0),
    "wake_fraction": (0.15, 0.25, 0.35),
    "rudder_hull_interaction": (0.2, 0.3, 0.4),
}
# scenarios where at least one controller is neither at 0 % nor 100 % in the main test (no floor/ceiling effect)
SCENARIOS = ["S4", "S8", "D1", "U2", "R3"]


def plant_config(sc, param: str, value):
    """Scenario config with ONE extra plant change. The scenario's own plant changes are kept
    (R3 is itself a mismatch scenario); the varied parameter is added on top (later entries win)."""
    overrides = tuple(sc.vessel_overrides) + (() if param == "nominal" else ((param, value),))
    return replace(sc.env_config(), vessel_overrides=overrides)


def run(job):
    sid, ctrl, param, value, n, model = job
    from controllers.ppo_controller import PPOController
    from experiments.runner import PIDAgent, make_env, run_episode
    sc = SCENARIO_BY_ID[sid]
    cfg = plant_config(sc, param, value)
    env = make_env(sc.conditions(), config=cfg)
    agent = PPOController(model) if ctrl == "PPO" else PIDAgent(env, load_pid_config())
    ms = [run_episode(env, agent, TEST_SEED_START + i, sc.conditions()) for i in range(n)]
    contact = [m["resultant_impact_speed"] for m in ms if m["outcome"] in ("success", "hard_contact")]
    succ = [m for m in ms if m["success"]]
    return {"scenario": sid, "controller": ctrl, "parameter": param, "value": value, "episodes": n,
            "success_rate": len(succ) / n,
            "median_impact_speed": float(np.median(contact)) if contact else float("nan"),
            "mean_position_error_success": float(np.mean([abs(m["position_error"]) for m in succ])) if succ else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--controllers", nargs="+", default=["PPO", "PID"])
    ap.add_argument("--out", default=str(ROOT / "data" / "results" / "parameter_sensitivity.csv"))
    args = ap.parse_args()
    jobs = []
    for sid in args.scenarios:
        for ctrl in args.controllers:
            jobs.append((sid, ctrl, "nominal", None, args.episodes, args.model))
            for p, (lo, _, hi) in PARAMETERS.items():
                for v in (lo, hi):
                    jobs.append((sid, ctrl, p, v, args.episodes, args.model))
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(run, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    piv = df.pivot_table(index=["parameter", "value"], columns="controller", values="success_rate", aggfunc="mean", dropna=False)
    print(piv.round(2).to_string())


if __name__ == "__main__":
    main()
