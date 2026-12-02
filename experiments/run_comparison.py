"""
experiments/run_comparison.py

Final test: PPO vs tuned PID on every scenario in experiments/scenarios.py,
N_TEST_EPISODES paired episodes each (seed i -> identical initial state and
gust sequence for both controllers).

    python training/select_model.py          # picks selected_model.zip on validation seeds
    python experiments/run_comparison.py

Outputs (data/results/):
    episodes.csv       one row per episode
    summary.csv        one row per scenario x controller (means, std, 95 % CI)
    paired_tests.csv   McNemar + Wilcoxon per scenario
    headline.json      overall numbers used in the report and README
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.metrics import (cluster_bootstrap, failure_modes, improvement, mean_ci,  # noqa: E402
                                 paired_tests, summarise, wilson)
from experiments.scenarios import N_TEST_EPISODES, SCENARIOS, TEST_SEED_START  # noqa: E402

DEFAULT_MODEL = ROOT / "models" / "ppo_berthing" / "selected_model.zip"   # chosen by training/select_model.py


def load_pid_config():
    from dataclasses import replace

    from controllers.pid_controller import PIDConfig
    path = ROOT / "controllers" / "pid_tuned.json"
    if path.exists():
        return replace(PIDConfig(), **json.loads(path.read_text())["config"])
    print("WARNING: controllers/pid_tuned.json not found - using default PID gains")
    return PIDConfig()


def model_timesteps(path: Path):
    """Actual training steps of the evaluated model (not the total run length)."""
    sel = path.parent / "model_selection.json"
    if path.name == "selected_model.zip" and sel.exists():
        return json.loads(sel.read_text()).get("selected_timesteps")
    import re
    m = re.search(r"_(\d+)_steps", path.name)
    return int(m.group(1)) if m else None


def run_job(job: tuple) -> list[dict]:
    """Run all episodes of one (scenario, controller) pair in a worker process."""
    sid, ctrl_name, model_path, n = job
    from controllers.ppo_controller import PPOController
    from experiments.runner import PIDAgent, make_env, run_episode
    from experiments.scenarios import SCENARIO_BY_ID
    sc = SCENARIO_BY_ID[sid]
    env = make_env(sc.conditions(), config=sc.env_config())
    agent = PPOController(model_path) if ctrl_name == "PPO" else PIDAgent(env, load_pid_config())
    rows = []
    for i in range(n):
        m = run_episode(env, agent, TEST_SEED_START + i, sc.conditions())
        m.update(scenario=sid, label=sc.label, group=sc.group, wind_kn=sc.wind_kn, current_kn=sc.current_kn)
        rows.append(m)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--episodes", type=int, default=N_TEST_EPISODES)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    jobs = [(s.sid, c, args.model, args.episodes) for s in SCENARIOS for c in ("PPO", "PID")]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for chunk in ex.map(run_job, jobs) for r in chunk]
    df = pd.DataFrame(rows)
    for col in ("position_error", "heading_error", "lateral_impact_speed", "longitudinal_impact_speed",
                "resultant_impact_speed", "yaw_rate_at_contact", "fender_energy_kJ", "violations"):
        if col not in df:
            df[col] = np.nan
    out = ROOT / "data" / "results"
    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=[c for c in ("log", "conditions", "error") if c in df]).to_csv(out / "episodes.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out / "summary.csv", index=False)
    tests = paired_tests(df)
    tests.to_csv(out / "paired_tests.csv", index=False)
    fm = failure_modes(df)
    fm.to_csv(out / "failure_modes.csv", index=False)

    # ---- headline numbers: matrix + direction scenarios (in-distribution) vs unseen ----
    head = {"episodes_per_scenario": args.episodes, "model": Path(args.model).name,
            "model_timesteps": model_timesteps(Path(args.model)),
            "test_seeds": [TEST_SEED_START, TEST_SEED_START + args.episodes - 1],
            "groups": {"in_distribution": ["matrix", "direction"], "unseen": ["unseen"], "robustness": ["robustness"]}}
    in_dist = df["group"].isin(["matrix", "direction"])
    for name, mask in (("in_distribution", in_dist), ("unseen", df["group"] == "unseen"),
                       ("robustness", df["group"] == "robustness"), ("out_of_distribution", ~in_dist),
                       ("all", df["group"].notna())):
        d = df[mask]
        block = {}
        for ctrl in ("PPO", "PID"):
            g = d[d["controller"] == ctrl]
            contact = g[g["outcome"].isin(["success", "hard_contact"])]
            k, n = int(g["success"].sum()), len(g)
            block[ctrl] = {
                "episodes": n, "success_rate": k / n, "success_ci": wilson(k, n),
                "collision_rate": float(g["collision"].mean()),
                "n_contacts": int(len(contact)), "n_no_contact": int(n - len(contact)),
                "impact_speed_all_contacts": mean_ci(contact["resultant_impact_speed"])[:3],
                "fender_energy_kJ_all_contacts": mean_ci(contact["fender_energy_kJ"])[:3],
                # robust summaries (heavy-tailed: a few hard collisions dominate the mean)
                "impact_speed_median_iqr": [float(contact["resultant_impact_speed"].median()),
                                            float(contact["resultant_impact_speed"].quantile(0.25)),
                                            float(contact["resultant_impact_speed"].quantile(0.75))] if len(contact) else [float("nan")] * 3,
                "fender_energy_median_iqr": [float(contact["fender_energy_kJ"].median()),
                                             float(contact["fender_energy_kJ"].quantile(0.25)),
                                             float(contact["fender_energy_kJ"].quantile(0.75))] if len(contact) else [float("nan")] * 3,
                "lateral_impact_all_contacts": mean_ci(contact["lateral_impact_speed"])[:3],
                "impact_speed_successful": mean_ci(g[g["success"]]["resultant_impact_speed"])[:3],
                "position_error_successful": mean_ci(g[g["success"]]["position_error"].abs())[:3],
                "time_to_berth_successful": mean_ci(g[g["success"]]["time"])[:3],
                "control_effort": mean_ci(g["control_effort"])[:3],
            }
        block["impact_speed_improvement_pct_all_contacts"] = improvement(
            block["PID"]["impact_speed_all_contacts"][0], block["PPO"]["impact_speed_all_contacts"][0])
        block["impact_speed_improvement_pct_successful"] = improvement(
            block["PID"]["impact_speed_successful"][0], block["PPO"]["impact_speed_successful"][0])
        block["position_error_improvement_pct_successful"] = improvement(
            block["PID"]["position_error_successful"][0], block["PPO"]["position_error_successful"][0])
        # pooled episodes share seeds -> cluster bootstrap over seed IDs for honest CIs
        block["bootstrap"] = cluster_bootstrap(d)
        head[name] = block
    # largest wind at which PPO kept >= 90 % success in the onshore wind series S1-S4
    wind_ok = [s for s in ("S1", "S2", "S3", "S4")
               if summ[(summ.scenario == s) & (summ.controller == "PPO")]["success_rate"].iloc[0] >= 0.9]
    head["ppo_max_onshore_wind_kn_with_90pct_success"] = max(
        [{"S1": 0, "S2": 5, "S3": 10, "S4": 15}[s] for s in wind_ok], default=None)
    head["n_paired_tests"] = int(len(tests))
    (out / "headline.json").write_text(json.dumps(head, indent=2, default=float))

    pd.set_option("display.width", 200)
    print(summ[["scenario", "controller", "success_rate", "collision_rate", "resultant_impact_speed_mean",
                "lateral_impact_speed_mean", "position_error_success_mean", "time_to_berth_mean"]].round(3).to_string())
    print(json.dumps({k: head[k] for k in ("in_distribution", "unseen")}, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
